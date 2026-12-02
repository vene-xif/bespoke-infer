//! Vulkan runtime for two cards: one instance, a device per card picked by PCI address, a compute queue and a
//! transfer queue per device, arenas addressed by buffer device address (shaders take 64-bit pointers in push
//! constants), pipelines with specialization constants, host memory imported into both devices
//! (`VK_EXT_external_memory_host`) for the card-to-card exchange, and a command recorder.
//! Patterns follow `sdk/vk` (arenas, push builder, recorder); extended for multi-device use.

use anyhow::{anyhow, bail, ensure, Context, Result};
use ash::vk;
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Arc;

pub struct Instance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
}

impl Instance {
    pub fn new() -> Result<Arc<Instance>> {
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        Ok(Arc::new(Instance { entry, instance }))
    }

    /// (physical device, name, PCI "bb:dd.f") of every device.
    pub fn devices(&self) -> Result<Vec<(vk::PhysicalDevice, String, String)>> {
        let mut out = vec![];
        for p in unsafe { self.instance.enumerate_physical_devices()? } {
            let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
            unsafe { self.instance.get_physical_device_properties2(p, &mut props2) };
            let name = unsafe { CStr::from_ptr(props2.properties.device_name.as_ptr()) }.to_string_lossy().into_owned();
            let addr = format!("{:02x}:{:02x}.{}", pci.pci_bus, pci.pci_device, pci.pci_function);
            out.push((p, name, addr));
        }
        Ok(out)
    }
}

/// Where an arena's memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// VRAM, host-mapped through the BAR: uploads by memcpy.
    Device,
    /// VRAM without a host mapping.
    DeviceOnly,
    /// System RAM visible to the GPU (GTT), host-coherent.
    Host,
    /// System RAM, CPU-cached: GPU writes, CPU reads.
    Readback,
}

/// A sub-allocation: device address plus host mapping (null for DeviceOnly).
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub addr: u64,
    pub ptr: *mut u8,
    pub bytes: usize,
    pub buf: vk::Buffer,
    pub off: usize,
}

unsafe impl Send for Slice {}
unsafe impl Sync for Slice {}

impl Slice {
    pub fn write<T: Copy>(&self, off_elems: usize, data: &[T]) {
        assert!(!self.ptr.is_null(), "write to a GPU-only slice");
        let n = std::mem::size_of_val(data);
        let off = off_elems * std::mem::size_of::<T>();
        assert!(off + n <= self.bytes, "slice write out of range ({} + {} > {})", off, n, self.bytes);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.ptr.add(off), n) };
    }
    pub fn read<T: Copy + Default>(&self, off_elems: usize, n: usize) -> Vec<T> {
        assert!(!self.ptr.is_null(), "read of a GPU-only slice");
        let mut v = vec![T::default(); n];
        let off = off_elems * std::mem::size_of::<T>();
        assert!(off + n * std::mem::size_of::<T>() <= self.bytes, "slice read out of range");
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(off), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        v
    }
    pub fn at(&self, byte_off: usize) -> u64 {
        assert!(byte_off <= self.bytes);
        self.addr + byte_off as u64
    }
    pub fn sub(&self, byte_off: usize, bytes: usize) -> Slice {
        assert!(byte_off + bytes <= self.bytes, "sub-slice out of range");
        Slice {
            addr: self.addr + byte_off as u64,
            ptr: if self.ptr.is_null() { self.ptr } else { unsafe { self.ptr.add(byte_off) } },
            bytes,
            buf: self.buf,
            off: self.off + byte_off,
        }
    }
}

struct Chunk {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    addr: u64,
    ptr: *mut u8,
    bytes: usize,
    used: usize,
}

/// Bump allocator over chunks of one memory type.
pub struct Arena {
    place: Place,
    chunk_bytes: usize,
    chunks: Vec<Chunk>,
    pub allocated: usize,
}

const ALIGN: usize = 256;

pub struct Pipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_bytes: u32,
    pub name: &'static str,
}

pub struct Gpu {
    pub inst: Arc<Instance>,
    pub idx: usize,
    pub name: String,
    pub pci: String,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub cq: vk::Queue,
    pub tq: vk::Queue,
    pub qf: u32,
    pub pool: vk::CommandPool,
    pub tpool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    ext_host: ash::ext::external_memory_host::Device,
    ext_fd: ash::khr::external_memory_fd::Device,
    pipes: std::cell::RefCell<HashMap<(&'static str, Vec<u32>), Arc<Pipe>>>,
    /// wave32 pipelines (P2.3 mix): separate cache so (name, spec) never collides with the wave64 pipeline
    pipes32: std::cell::RefCell<HashMap<(&'static str, Vec<u32>), Arc<Pipe>>>,
    pub ts_period: f64,
    /// the device can run wave64 (GCN); otherwise its native subgroup size is used
    pub wave64: bool,
    /// the device can run wave32 (requiredSubgroupSize = 32 pipelines; mix-only, decode P2.3)
    pub wave32: bool,
    /// maxComputeWorkGroupSize[0]: the autotuner skips workgroup sizes the device cannot run (WAVES = 16 needs 1024)
    pub max_wg: u32,
}

/// Allocation-only clone: shares the device / queues / instance, gets a fresh (unused) pipeline cache.
/// Used by the lazy host arena in `kv::HostSlots` (which must not touch the engine's borrow state).
impl Clone for Gpu {
    fn clone(&self) -> Gpu {
        Gpu {
            inst: self.inst.clone(),
            idx: self.idx,
            name: self.name.clone(),
            pci: self.pci.clone(),
            pdev: self.pdev,
            device: self.device.clone(),
            cq: self.cq,
            tq: self.tq,
            qf: self.qf,
            pool: self.pool,
            tpool: self.tpool,
            mem_props: self.mem_props,
            ext_host: self.ext_host.clone(),
            ext_fd: self.ext_fd.clone(),
            pipes: std::cell::RefCell::new(HashMap::new()),
            pipes32: std::cell::RefCell::new(HashMap::new()),
            ts_period: self.ts_period,
            wave64: self.wave64,
            wave32: self.wave32,
            max_wg: self.max_wg,
        }
    }
}

impl Gpu {
    /// Open the device at PCI address `pci` ("06:00.0").
    pub fn open(inst: &Arc<Instance>, pci: &str, idx: usize) -> Result<Gpu> {
        // a PCI address ("06:00.0") or a device name substring ("llvmpipe" for CPU-side correctness runs)
        let (pdev, name, addr) = inst
            .devices()?
            .into_iter()
            .find(|(_, n, a)| a == pci || n.contains(pci))
            .ok_or_else(|| anyhow!("no Vulkan device {pci}"))?;
        let ii = &inst.instance;
        let fams = unsafe { ii.get_physical_device_queue_family_properties(pdev) };
        // compute-only family (async compute): two queues, one for compute and one for transfers
        let qf = fams
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| fams.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or_else(|| anyhow!("{name}: no compute queue family"))? as u32;
        let nq = fams[qf as usize].queue_count.min(2);
        let prio = [1.0f32, 0.5];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio[..nq as usize])];
        // L-020a5 / L-041: the FP16 LDS staging (and the packed-f16 QK / PV arms) declares the SPIR-V
        // Float16 capability on Workgroup variables, which needs the shaderFloat16 feature. Query
        // support before enabling (separate structs: chaining the enable structs into the query would
        // overwrite the requested values with the driver's report); if absent, the GEMM / attn_pf FP16
        // toggles are forced off and an explicit request (=1, or attn_pf =2/5/6) is a hard error.
        let mut q12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut q13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut qf2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q12).push_next(&mut q13);
        unsafe { ii.get_physical_device_features2(pdev, &mut qf2) };
        let f16 = q12.shader_float16 != 0;
        // Vulkan 1.3 shaderIntegerDotProduct: SPV_KHR_integer_dot_product's OpSDot (dotPacked4x8EXT).
        // RADV/gfx1030 reports integerDotProduct4x8BitPackedSignedAccelerated, but gate on the feature
        // so older/other drivers silently keep the gemm2 f32 path (CHERRY_MMQ=1 included).
        let dot_i8 = q13.shader_integer_dot_product != 0;
        if !dot_i8 {
            if std::env::var("CHERRY_MMQ").is_ok_and(|v| v == "1") {
                eprintln!("{name}: shaderIntegerDotProduct unsupported: CHERRY_MMQ stays off (gemm2)");
            }
            crate::engine::set_mmq_support(false);
        }
        if !f16 {
            let wanted = std::env::var("CHERRY_GEMM2_F16").is_ok_and(|x| x.trim() == "1")
                || std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|x| matches!(x.trim(), "1" | "2" | "5" | "6"));
            anyhow::ensure!(
                !wanted,
                "{name}: shaderFloat16 unsupported but a GEMM/attn_pf FP16 toggle was requested (=1 / attn_pf =2, =5 or =6)"
            );
            eprintln!("{}: shaderFloat16 unsupported: gemm2 / attn_pf FP16 staging stays off", name);
            crate::engine::set_f16_support(false);
        }
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(f16) // L-020a5: Float16 capability in Workgroup tiles
            .shader_int8(true)
            .buffer_device_address(true)
            .storage_buffer8_bit_access(true)
            .scalar_block_layout(true)
            .timeline_semaphore(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true).shader_integer_dot_product(dot_i8);
        let core = vk::PhysicalDeviceFeatures::default().shader_int16(true).shader_int64(true);
        // external_memory_host: kept for host imports; external_memory_fd + dma_buf: the inter-card exchange area is
        // GTT memory exported by card A and imported by card B (a regular BO: imported host memory is revalidated by
        // the kernel on every submission, ~14 us per MB)
        let exts = [c"VK_EXT_external_memory_host".as_ptr(), c"VK_KHR_external_memory_fd".as_ptr(), c"VK_EXT_external_memory_dma_buf".as_ptr()];
        let info = vk::DeviceCreateInfo::default()
            .enabled_extension_names(&exts)
            .queue_create_infos(&qinfo)
            .enabled_features(&core)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        let device = unsafe { ii.create_device(pdev, &info, None) }.with_context(|| format!("creating device {name}"))?;
        let cq = unsafe { device.get_device_queue(qf, 0) };
        let tq = unsafe { device.get_device_queue(qf, nq - 1) };
        let mk_pool = || unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        };
        let pool = mk_pool()?;
        let tpool = mk_pool()?;
        let mem_props = unsafe { ii.get_physical_device_memory_properties(pdev) };
        let ext_host = ash::ext::external_memory_host::Device::new(ii, &device);
        let ext_fd = ash::khr::external_memory_fd::Device::new(ii, &device);
        let props = unsafe { ii.get_physical_device_properties(pdev) };
        let ts_period = props.limits.timestamp_period as f64;
        let max_wg = props.limits.max_compute_work_group_size[0];
        let mut sgp = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sgp);
        unsafe { ii.get_physical_device_properties2(pdev, &mut p2) };
        let wave64 = sgp.min_subgroup_size <= 64 && sgp.max_subgroup_size >= 64;
        let wave32 = sgp.min_subgroup_size <= 32 && sgp.max_subgroup_size >= 32;
        Ok(Gpu {
            inst: inst.clone(),
            idx,
            name: format!("{name} [{addr}]"),
            pci: addr,
            pdev,
            device,
            cq,
            tq,
            qf,
            pool,
            tpool,
            mem_props,
            ext_host,
            ext_fd,
            pipes: Default::default(),
            pipes32: Default::default(),
            ts_period,
            wave64,
            wave32,
            max_wg,
        })
    }

    fn mem_type(&self, bits: u32, place: Place) -> Result<u32> {
        let want = match place {
            Place::Device => vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            Place::DeviceOnly => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            Place::Host => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            Place::Readback => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
        };
        let mp = &self.mem_props;
        let strict = (0..mp.memory_type_count).find(|&i| {
            let f = mp.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0
                && f.contains(want)
                && (matches!(place, Place::Device | Place::DeviceOnly) || !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                && (place != Place::DeviceOnly || !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
                && !f.contains(vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD)
        });
        // unified-memory devices (llvmpipe): any type with the wanted flags
        strict
            .or_else(|| (0..mp.memory_type_count).find(|&i| bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want)))
            .ok_or_else(|| anyhow!("{}: no memory type for {place:?}", self.name))
    }

    fn buffer_usage() -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
    }

    /// Host-visible system memory (GTT) exported as a dma-buf: (mapped slice, fd for import_dmabuf on another device).
    pub fn export_dmabuf(&self, bytes: usize) -> Result<(Slice, i32)> {
        let d = &self.device;
        let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(Self::buffer_usage()).push_next(&mut ext), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let mp = &self.mem_props;
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mt = (0..mp.memory_type_count)
            .find(|&i| {
                let f = mp.memory_types[i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0 && f.contains(want) && !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| anyhow!("{}: no host-visible system memory type for the dma-buf", self.name))?;
        let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(ht);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut exp).push_next(&mut flags),
                None,
            )
        }
        .map_err(|e| anyhow!("{}: exportable allocation of {} MiB: {e}", self.name, bytes >> 20))?;
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        let ptr = unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? } as *mut u8;
        let fd = unsafe { self.ext_fd.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(ht))? };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok((Slice { addr, ptr, bytes, buf, off: 0 }, fd))
    }

    /// Import a dma-buf exported by another device (export_dmabuf); `ptr` is the exporter's host mapping.
    pub fn import_dmabuf(&self, fd: i32, bytes: usize, ptr: *mut u8) -> Result<Slice> {
        let d = &self.device;
        let ht = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(Self::buffer_usage()).push_next(&mut ext), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let mut fp = vk::MemoryFdPropertiesKHR::default();
        unsafe { self.ext_fd.get_memory_fd_properties(ht, fd, &mut fp)? };
        let bits = fp.memory_type_bits & req.memory_type_bits;
        let mp = &self.mem_props;
        let mt = (0..mp.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
            .or_else(|| (0..mp.memory_type_count).find(|&i| bits & (1 << i) != 0))
            .ok_or_else(|| anyhow!("{}: no memory type for the imported dma-buf", self.name))?;
        let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(ht).fd(fd);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut imp).push_next(&mut flags),
                None,
            )
        }
        .map_err(|e| anyhow!("{}: importing the dma-buf ({} MiB): {e}", self.name, bytes >> 20))?;
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(Slice { addr, ptr, bytes, buf, off: 0 })
    }

    /// Import `bytes` of host memory at `ptr` (page aligned) as a buffer of this device.
    pub fn import_host(&self, ptr: *mut u8, bytes: usize) -> Result<Slice> {
        ensure!(ptr as usize % 4096 == 0 && bytes % 4096 == 0, "host import needs page alignment");
        let d = &self.device;
        let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ht);
        let info = vk::BufferCreateInfo::default().size(bytes as u64).usage(Self::buffer_usage()).push_next(&mut ext);
        let buf = unsafe { d.create_buffer(&info, None)? };
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = unsafe { (self.ext_host.fp().get_memory_host_pointer_properties_ext)(self.device.handle(), ht, ptr as *const _, &mut hp) };
        ensure!(r == vk::Result::SUCCESS, "vkGetMemoryHostPointerPropertiesEXT: {r}");
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let bits = hp.memory_type_bits & req.memory_type_bits;
        let mp = &self.mem_props;
        let mt = (0..mp.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT))
            .or_else(|| (0..mp.memory_type_count).find(|&i| bits & (1 << i) != 0))
            .ok_or_else(|| anyhow!("{}: no memory type for imported host memory", self.name))?;
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ht).host_pointer(ptr as *mut _);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(bytes as u64).memory_type_index(mt).push_next(&mut imp).push_next(&mut flags),
                None,
            )
        }
        .map_err(|e| anyhow!("{}: importing {} MiB of host memory: {e}", self.name, bytes >> 20))?;
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(Slice { addr, ptr, bytes, buf, off: 0 })
    }

    /// Pipeline for shader `name` with specialization constants `spec` (constant_id = index).
    pub fn pipe(&self, name: &'static str, spec: &[u32]) -> Result<Arc<Pipe>> {
        let key = (name, spec.to_vec());
        if let Some(p) = self.pipes.borrow().get(&key) {
            return Ok(p.clone());
        }
        let spirv = crate::spirv::get(name);
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let d = &self.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let push_bytes = 256u32;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };
        let entries: Vec<vk::SpecializationMapEntry> =
            (0..spec.len()).map(|i| vk::SpecializationMapEntry::default().constant_id(i as u32).offset(4 * i as u32).size(4)).collect();
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(64);
        let mut stage =
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&si);
        if self.wave64 {
            stage = stage.push_next(&mut sg);
        }
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| anyhow!("pipeline {name} {spec:?}: {e}"))?[0];
        unsafe { d.destroy_shader_module(module, None) };
        let p = Arc::new(Pipe { pipeline, layout, push_bytes, name });
        self.pipes.borrow_mut().insert(key, p.clone());
        Ok(p)
    }

    /// Device runs a 32-lane wave (or a native size the wave32 shaders accept): `Gpu::pipe_w32` is usable.
    pub fn supports_w32(&self) -> bool {
        self.wave32
    }

    /// Pipeline for shader `name` with the subgroup forced to 32 (`requiredSubgroupSize = 32`), specialization
    /// constants as in `Gpu::pipe`. Only for shaders written for a wave32 reduction tree (mix_a_32 / mix_b_32,
    /// decode P2.3); every other shader keeps `Gpu::pipe` and wave64. Cached apart from `pipe` so the same
    /// (name, spec) never collides with the wave64 pipeline. Errors when the device has no 32-lane subgroup,
    /// which is why callers must gate on `supports_w32()`.
    pub fn pipe_w32(&self, name: &'static str, spec: &[u32]) -> Result<Arc<Pipe>> {
        ensure!(self.wave32, "{}: device cannot force a 32-lane subgroup", self.name);
        let key = (name, spec.to_vec());
        if let Some(p) = self.pipes32.borrow().get(&key) {
            return Ok(p.clone());
        }
        let spirv = crate::spirv::get(name);
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let d = &self.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let push_bytes = 256u32;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };
        let entries: Vec<vk::SpecializationMapEntry> =
            (0..spec.len()).map(|i| vk::SpecializationMapEntry::default().constant_id(i as u32).offset(4 * i as u32).size(4)).collect();
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&si)
            .push_next(&mut sg);
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }
            .map_err(|(_, e)| anyhow!("pipeline {name} (wave32) {spec:?}: {e}"))?[0];
        unsafe { d.destroy_shader_module(module, None) };
        let p = Arc::new(Pipe { pipeline, layout, push_bytes, name });
        self.pipes32.borrow_mut().insert(key, p.clone());
        Ok(p)
    }

    /// (used, budget) of the device-local heap via VK_EXT_memory_budget when present.
    pub fn vram_total(&self) -> u64 {
        let mp = &self.mem_props;
        (0..mp.memory_heap_count as usize)
            .filter(|&i| mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|i| mp.memory_heaps[i].size)
            .max()
            .unwrap_or(0)
    }

    /// (used, total) VRAM bytes as the kernel driver reports them (amdgpu sysfs), all processes included.
    pub fn vram_sysfs(&self) -> Option<(u64, u64)> {
        let dir = format!("/sys/bus/pci/devices/0000:{}", self.pci);
        let rd = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).ok()?.trim().parse::<u64>().ok();
        Some((rd("mem_info_vram_used")?, rd("mem_info_vram_total")?))
    }

    pub fn fence(&self) -> Result<vk::Fence> {
        Ok(unsafe { self.device.create_fence(&vk::FenceCreateInfo::default(), None)? })
    }
}

impl Arena {
    pub fn new(place: Place, chunk_bytes: usize) -> Arena {
        Arena { place, chunk_bytes, chunks: vec![], allocated: 0 }
    }

    pub fn new_chunk(&mut self, g: &Gpu, bytes: usize) -> Result<()> {
        let d = &g.device;
        let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(Gpu::buffer_usage()), None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let mt = g.mem_type(req.memory_type_bits, self.place)?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut flags), None)
        }
        .map_err(|e| anyhow!("{}: allocating {} MiB of {:?} memory: {e}", g.name, bytes >> 20, self.place))?;
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        let ptr = if self.place == Place::DeviceOnly {
            std::ptr::null_mut()
        } else {
            unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 }
        };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        self.chunks.push(Chunk { buf, mem, addr, ptr, bytes, used: 0 });
        self.allocated += bytes;
        Ok(())
    }

    pub fn alloc(&mut self, g: &Gpu, bytes: usize) -> Result<Slice> {
        let bytes = bytes.max(16).next_multiple_of(ALIGN);
        if let Some(c) = self.chunks.last_mut() {
            if c.used + bytes <= c.bytes {
                let ptr = if c.ptr.is_null() { c.ptr } else { unsafe { c.ptr.add(c.used) } };
                let s = Slice { addr: c.addr + c.used as u64, ptr, bytes, buf: c.buf, off: c.used };
                c.used += bytes;
                return Ok(s);
            }
        }
        // L-017: the 4 GiB single-allocation guard is a VRAM sanity bound; a Host (pinned RAM)
        // arena is sized by the host memory budget, not the card (512k-token KV pool = 6.1 GiB).
        if self.place != Place::Host && bytes > 0xFFFF_0000 {
            bail!("single allocation of {} MiB exceeds the 4 GiB limit", bytes >> 20);
        }
        self.new_chunk(g, bytes.max(self.chunk_bytes))?;
        self.alloc(g, bytes)
    }

    pub fn free_all(&mut self, g: &Gpu) {
        for c in self.chunks.drain(..) {
            unsafe {
                if !c.ptr.is_null() {
                    g.device.unmap_memory(c.mem);
                }
                g.device.destroy_buffer(c.buf, None);
                g.device.free_memory(c.mem, None);
            }
        }
        self.allocated = 0;
    }
}

/// Exact-size allocation: collect sizes, then allocate chunks (each at most 3.75 GiB) holding them back to back,
/// so no chunk tail is wasted.
#[derive(Default)]
pub struct Plan {
    sizes: Vec<usize>,
}

impl Plan {
    pub fn new() -> Plan {
        Plan::default()
    }
    pub fn add(&mut self, bytes: usize) -> usize {
        self.sizes.push(bytes.max(16).next_multiple_of(ALIGN));
        self.sizes.len() - 1
    }
    pub fn total(&self) -> usize {
        self.sizes.iter().sum()
    }
    pub fn commit(&self, g: &Gpu, arena: &mut Arena) -> Result<Vec<Slice>> {
        const MAX: usize = 0xF000_0000;
        let mut out = Vec::with_capacity(self.sizes.len());
        let mut i = 0;
        while i < self.sizes.len() {
            let mut j = i;
            let mut sum = 0;
            while j < self.sizes.len() && (sum + self.sizes[j] <= MAX || j == i) {
                sum += self.sizes[j];
                j += 1;
            }
            arena.new_chunk(g, sum)?;
            for k in i..j {
                out.push(arena.alloc(g, self.sizes[k])?);
            }
            i = j;
        }
        Ok(out)
    }
}

/// mmv3 specialization for a weight row and batch: [R rows per workgroup, shared words per row, KX staged floats]
/// Budget ~30 KB of shared memory per workgroup (two workgroups per CU): activations first (when NB x K fits in
/// 18 KB), then as many rows as fit in the rest (at most 16).
pub fn mmv3_spec(row_bytes: usize, k: usize, nb: usize) -> [u32; 3] {
    let rw = (row_bytes + 7) / 4;
    let kx = if nb * k * 4 <= 18 * 1024 { k } else { 0 };
    let budget_words = (30 * 1024 - nb * kx * 4) / 4;
    let budget_words = budget_words.min(4096).max(rw);
    let mut r = 16usize;
    while r > 1 && r * rw > budget_words {
        r /= 2;
    }
    [r as u32, rw as u32, kx as u32]
}

/// mmv4 specialization for a weight row: [R rows per workgroup, shared words per row, units per thread]
pub fn mmv4_spec(row_bytes: usize, k: usize, r: usize) -> [u32; 3] {
    let rw = ((row_bytes + 7) / 4).next_multiple_of(4);
    [r as u32, rw as u32, (k / 8).div_ceil(256) as u32]
}

/// Formats mmv6 decodes (F32 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ4_NL / NVFP4).
/// The F32 / BF16 members are new (engine LOG L-003); ledger toggle CHERRY_NO_MMV6_F32=1 restricts back to the
/// quantized-only set.
pub fn mmv6_fmt(fmt: u32) -> bool {
    if fmt <= 1 {
        return std::env::var("CHERRY_NO_MMV6_F32").is_err();
    }
    (2..=11).contains(&fmt)
}

/// mmv6 rows per wave for a row width: small K (2 or 4 groups of 32) splits the wave over more rows (L-003). L-004:
/// also 16 rows / 4 lanes when G = K/32 is a multiple of 4 but not of 8 (the K = 1152 experts, G = 36: with LPR = 8
/// the last superblock iteration runs half-idle; with LPR = 4 every lane does exactly 9), for the formats whose
/// group decode is per-group (F32 / BF16 / Q8_0 / IQ4_NL / NVFP4 — the byte-oriented K-quant / IQ2/IQ3 paths split
/// each superblock across all 8 lanes and never appear with G % 8 != 0 in this model). Ledger toggle
/// CHERRY_NO_MMV6_G36=1 restores the L-003 rule.
pub fn mmv6_rpw(fmt: u32, k: usize) -> usize {
    let g = k / 32;
    if g == 2 {
        32
    } else if g == 4 {
        16
    } else if g % 4 == 0
        && g % 8 != 0
        && (fmt <= 2 || fmt == 10 || fmt == 11)
        && std::env::var("CHERRY_NO_MMV6_G36").is_err()
    {
        16
    } else {
        8
    }
}

/// BSOA tile64 decode overrides `mmv6_rpw` with 32 rows per wave (LPR = 2): 16 rows x 2 groups per
/// half-warp gives two whole 32-B sectors per field, and the local xor4/xor2/xor1 tree is bit-exact.
pub const MMV6_BSOA_RPW: usize = 32;

/// Formats mmv7 (batched decode) decodes: F32 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_NL (fmt 10, decode
/// wave 8: the 18-byte block + a 16-entry codebook staged in WT[0..15]; nibble order matches
/// dequantize_row_iq4_nl). NVFP4 (11) and the IQ2/IQ3 set stay out - no group_w branch / untested.
pub fn mmv7_fmt(fmt: u32) -> bool {
    matches!(fmt, 0..=5) || fmt == 10
}

/// mmv7 specialization: [fmt, max rows, groups, waves, workgroup size]
pub fn mmv7_spec(fmt: u32, nb: u32, k: usize, waves: u32) -> Vec<u32> {
    vec![fmt, nb, (k / 32) as u32, waves, 64 * waves]
}

/// Index of the SITU flag in mmv6 specialization vectors (shader constant_id 12).
pub const MMV6_SITU_IDX: usize = 12;
/// Index of the SoA plane-layout flag in mmv6 specialization vectors (shader constant_id 13). Specs built without
/// it keep the shader default 0 (canonical GGUF bytes).
pub const MMV6_SOA_IDX: usize = 13;
/// Append the SoA layout kind to an mmv6 specialization vector (`mmv6_spec*` return exactly `MMV6_SOA_IDX`
/// entries, so the kind lands on constant_id 13). Pipelines cache on the whole vector: canonical (no append),
/// row-major (1) and block-major BSOA (2) specs never alias.
pub fn mmv6_spec_soa(mut spec: Vec<u32>, soa_kind: u32) -> Vec<u32> {
    debug_assert_eq!(spec.len(), MMV6_SOA_IDX);
    spec.push(soa_kind);
    spec
}
/// mmv6 specialization: [fmt, moe, groups, tables in LDS, waves, workgroup size, unroll, sign mode, x layout, knock-out, rows per wave, sorted pairs, situ]
pub fn mmv6_spec(fmt: u32, moe: bool, k: usize, waves: u32) -> Vec<u32> {
    mmv6_spec_tl(fmt, moe, k, waves, None, false)
}

/// mmv6 specialization with the full autotune axis (decode wave 1): `waves` up to 16 (workgroup size 64 * waves must
/// fit `Gpu::max_wg`), `unr` 0 = rolled superblock loop ([[dont_unroll]]) / 1 = compiler-unrolled, `xlds` 2 = x padded
/// in LDS / 0 = global reads, `sgn` 0 = sign masks on x (bit 31 flip) / 1 = sign inserted into the grid value's sign
/// bits / 2 = 512-entry LDS sign table (benchmark only; the MoE autotune explores only 0 and 1), `situ` = fused MoE
/// gate_up SiTU epilogue (wave64; a wave covers RPW/2 gate/up pairs, so the grid sized for the full 2*ff rows is
/// unchanged). Every (waves, tlds, unr, xlds, sgn 0/1) combination keeps the exact per-row FMA reduction order:
/// the sign flip is exact bit algebra (including signed zeros) and all variants are bit-identical.
pub fn mmv6_spec_full(fmt: u32, moe: bool, k: usize, waves: u32, tlds: Option<bool>, unr: u32, xlds: u32, sgn: u32, sorted: bool, situ: bool) -> Vec<u32> {
    vec![
        fmt,
        moe as u32,
        (k / 32) as u32,
        tlds.unwrap_or((6..=11).contains(&fmt)) as u32,
        waves,
        64 * waves,
        unr,
        sgn,
        xlds,
        0,
        mmv6_rpw(fmt, k) as u32,
        if moe && sorted { 1 } else { 0 },
        situ as u32, // SITU (constant_id 12); fused MoE gate_up pipelines set this to 1
    ]
}

/// Fixed tuned BSOA decode specialization: WAVES given by the caller (production = 4), SGN = 1,
/// TLDS = 1, XLDS = 2, UNR = 0, RPIO = `MMV6_BSOA_RPW` instead of `mmv6_rpw`. The SOA kind is appended
/// by `mmv6_spec_soa` at the call site so canonical/row-major/block-major pipelines never alias.
pub fn mmv6_spec_bsoa(fmt: u32, moe: bool, k: usize, waves: u32, sorted: bool, situ: bool) -> Vec<u32> {
    let mut s = mmv6_spec_full(fmt, moe, k, waves, Some(true), 0, 2, 1, sorted, situ);
    s[10] = MMV6_BSOA_RPW as u32; // constant_id 10 = RPIO
    s
}

/// mmv6 specialization with an explicit codebook-in-LDS choice (autotune explores both for the IQ formats).
/// `sorted`: ids[64 + z] holds the stable pair permutation - moe_pair_order's (L-025) or router_dedup's
/// Phase 3 mirror (spec §2), identical tables (only for MoE pipelines with <= 64 pairs).
/// The pre-wave-1 defaults: UNR = 0 (rolled loop), XLDS = 2 (x padded in LDS), no SiTU.
pub fn mmv6_spec_tl(fmt: u32, moe: bool, k: usize, waves: u32, tlds: Option<bool>, sorted: bool) -> Vec<u32> {
    mmv6_spec_full(fmt, moe, k, waves, tlds, 0, 2, 0, sorted, false)
}

/// Little-endian push constants with scalar layout (u64 aligned to 8, 32-bit to 4).
#[derive(Default, Clone)]
pub struct Push(pub Vec<u8>);

impl Push {
    pub fn new() -> Push {
        Push(Vec::with_capacity(128))
    }
    fn align(&mut self, a: usize) {
        while self.0.len() % a != 0 {
            self.0.push(0);
        }
    }
    pub fn p(mut self, v: u64) -> Push {
        self.align(8);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u(mut self, v: u32) -> Push {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f(mut self, v: f32) -> Push {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    /// The three expert-local SoA plane offsets (`soa_a, soa_b, soa_c`): zeros for canonical tensors, so every
    /// push has the same length whatever the layout. Ordering is fixed per shader: after `tabs` in mmv6 (beta /
    /// lb follow for SITU = 1), after `list` in mmv6_moe_dedup, after `acc` in the prefill GEMMs.
    pub fn soa(mut self, s: Option<crate::model::Soa>) -> Push {
        let (a, b, c) = s.map_or((0, 0, 0), |v| (v.a, v.b, v.c));
        self = self.u(a);
        self = self.u(b);
        self.u(c)
    }
}

/// A command buffer being recorded. Every dispatch is followed by a full barrier (correct before fast), emitted
/// before the next command (so a dispatch's explicit barrier requests merge). The first command of a buffer waits
/// for all earlier submissions.
pub struct Rec {
    pub cb: vk::CommandBuffer,
    pub dispatches: usize,
    /// debug: submit and wait after every dispatch, calling `on_step` with the kernel name
    pub step: Option<(vk::Queue, vk::Fence)>,
    pub on_step: Option<Box<dyn FnMut(&'static str) -> Result<()>>>,
    prof: Option<(vk::QueryPool, Vec<&'static str>)>,
    pub tag: Option<&'static str>,
    /// inside a group, dispatches AND copies are independent: no barrier between them (one at group_end).
    /// P1 (decode wave 1): a copy in a group must not read what a same-group dispatch writes, and vice versa.
    pub grouped: bool,
    /// a barrier is owed before the next command; writes since the last barrier came from (compute, transfer)
    pending: bool,
    wrote: (bool, bool),
}

#[derive(Clone, Copy, PartialEq)]
enum Next {
    Dispatch,
    Indirect,
    Copy,
}

impl Rec {
    pub fn group_begin(&mut self) {
        self.group_begin_t("");
    }
    /// AUX_NO_GROUPS: every dispatch gets its barrier; AUX_NO_GROUP=tag,..: only the groups with those tags (debugging
    /// hazards between "independent" dispatches)
    pub fn group_begin_t(&mut self, tag: &str) {
        let off = std::env::var("AUX_NO_GROUPS").is_ok() || std::env::var("AUX_NO_GROUP").is_ok_and(|v| v.split(',').any(|t| t == tag));
        self.grouped = !off;
    }
    pub fn group_end(&mut self, g: &Gpu) {
        if self.grouped {
            self.grouped = false;
            self.barrier(g);
        }
    }

    pub fn new(g: &Gpu, transfer: bool) -> Result<Rec> {
        let pool = if transfer { g.tpool } else { g.pool };
        let cb = unsafe { g.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))? }[0];
        Ok(Rec { cb, dispatches: 0, step: None, on_step: None, prof: None, tag: None, grouped: false, pending: false, wrote: (false, false) })
    }

    pub fn begin(&mut self, g: &Gpu, prof: bool) -> Result<()> {
        unsafe {
            g.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
            g.device.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default())?;
        }
        self.dispatches = 0;
        // the first command waits for everything earlier in submission order (earlier command buffers on this queue:
        // a barrier's scopes span submissions, and the previous buffer ends without a device-side one)
        self.pending = true;
        self.wrote = (true, true);
        if prof {
            if self.prof.is_none() {
                let qp = unsafe {
                    g.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(8192), None)?
                };
                self.prof = Some((qp, vec![]));
            }
            let (qp, names) = self.prof.as_mut().unwrap();
            names.clear();
            unsafe {
                g.device.cmd_reset_query_pool(self.cb, *qp, 0, 8192);
                g.device.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 0);
            }
        } else if let Some((_, names)) = self.prof.as_mut() {
            names.clear();
        }
        Ok(())
    }

    pub fn barrier(&mut self, _g: &Gpu) {
        self.pending = true;
    }

    /// Emit the owed barrier before the next command: one full barrier (compute and transfer writes before compute,
    /// transfer and indirect-argument reads). A stage-exact variant (compute-only between dispatches) saved nothing
    /// measurable and coincided with intermittent compute-ring hangs on card B (LOG L-016), so it is not used.
    fn sync(&mut self, g: &Gpu, _next: Next) {
        if !self.pending {
            return;
        }
        self.pending = false;
        self.wrote = (false, false);
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::INDIRECT_COMMAND_READ,
            )];
        unsafe {
            g.device.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            )
        };
    }

    fn stamp(&mut self, g: &Gpu, name: &'static str) {
        if let Some((qp, names)) = &mut self.prof {
            if names.len() < 8190 {
                names.push(self.tag.unwrap_or(name));
                unsafe { g.device.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, names.len() as u32) };
            }
        }
    }

    pub fn dispatch(&mut self, g: &Gpu, p: &Pipe, push: &Push, groups: (u32, u32, u32)) {
        assert!(push.0.len() as u32 <= p.push_bytes, "{}: push constants {} > {}", p.name, push.0.len(), p.push_bytes);
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return;
        }
        self.sync(g, Next::Dispatch);
        self.wrote.0 = true;
        let d = &g.device;
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            let mut bytes = push.0.clone();
            bytes.resize(p.push_bytes as usize, 0);
            d.cmd_push_constants(self.cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch(self.cb, groups.0, groups.1, groups.2);
        }
        if !self.grouped || self.step.is_some() {
            self.barrier(g);
        }
        self.stamp(g, p.name);
        self.dispatches += 1;
        self.maybe_step(g, p.name);
    }

    fn maybe_step(&mut self, g: &Gpu, name: &'static str) {
        if let Some((q, f)) = self.step {
            if std::env::var("AUX_TRACE").is_ok() {
                eprintln!("[trace] {} {name}", g.name);
            }
            unsafe {
                self.host_barrier(g);
                g.device.end_command_buffer(self.cb).unwrap();
                let cbs = [self.cb];
                g.device.reset_fences(&[f]).unwrap();
                g.device.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cbs)], f).unwrap();
                g.device.wait_for_fences(&[f], true, u64::MAX).unwrap();
                g.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty()).unwrap();
                g.device.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            }
            if let Some(cb) = self.on_step.as_mut() {
                if let Err(e) = cb(name) {
                    panic!("step check after {name}: {e}");
                }
            }
        }
    }

    /// Dispatch with the group counts read from `args` (3 x u32) at dispatch time.
    pub fn dispatch_indirect(&mut self, g: &Gpu, p: &Pipe, push: &Push, args: &Slice) {
        self.sync(g, Next::Indirect);
        self.wrote.0 = true;
        let d = &g.device;
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            let mut bytes = push.0.clone();
            bytes.resize(p.push_bytes as usize, 0);
            d.cmd_push_constants(self.cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch_indirect(self.cb, args.buf, args.off as u64);
        }
        // P2 3a: same rule as dispatch/copy_at: inside a group consecutive independent commands
        // share the barrier at group_end. The only in-group indirect is the attention L1152 group
        // (attn3 / attn2-fallback ∥ kv_commit: attention reads cache cells < base + the batch
        // planes, the commit writes cells >= base). Every other dispatch_indirect site runs
        // outside a group (audit: dspark.rs and selftest.rs record with no groups; the qsa_union
        // consumer at engine.rs keeps its explicit rec.barrier for the qargs INDIRECT_COMMAND_READ).
        if !self.grouped || self.step.is_some() {
            self.barrier(g);
        }
        self.stamp(g, p.name);
        self.dispatches += 1;
        // L-041b: step/debug mode must observe this dispatch too (the new qsa_cache_fill site
        // relies on it exactly like dispatch / copy_at).
        self.maybe_step(g, p.name);
    }

    pub fn copy(&mut self, g: &Gpu, src: &Slice, dst: &Slice, bytes: usize) {
        assert!(bytes <= src.bytes && bytes <= dst.bytes, "copy out of range");
        if bytes == 0 {
            return;
        }
        self.copy_at(g, src, 0, dst, 0, bytes);
    }
    /// byte copy `src[src_byte .. + bytes] -> dst[dst_byte .. + bytes]` (audit / debug readbacks)
    pub fn copy_at(&mut self, g: &Gpu, src: &Slice, src_byte: usize, dst: &Slice, dst_byte: usize, bytes: usize) {
        assert!(src_byte + bytes <= src.bytes && dst_byte + bytes <= dst.bytes, "copy_at out of range");
        if bytes == 0 {
            return;
        }
        self.sync(g, Next::Copy);
        self.wrote.1 = true;
        let region = [vk::BufferCopy::default().src_offset((src.off + src_byte) as u64).dst_offset((dst.off + dst_byte) as u64).size(bytes as u64)];
        unsafe { g.device.cmd_copy_buffer(self.cb, src.buf, dst.buf, &region) };
        // P1 (decode wave 1): inside a group consecutive independent copies share the barrier at group_end
        // (same rule as dispatch); the next command outside the group still syncs.
        if !self.grouped || self.step.is_some() {
            self.barrier(g);
        }
        self.stamp(g, "copy");
        self.dispatches += 1;
        self.maybe_step(g, "copy");
    }

    /// Fill `bytes` of `dst` with the 32-bit pattern `v` (debugging: poison buffers).
    pub fn fill(&mut self, g: &Gpu, dst: &Slice, bytes: usize, v: u32) {
        self.sync(g, Next::Copy);
        self.wrote.1 = true;
        unsafe { g.device.cmd_fill_buffer(self.cb, dst.buf, dst.off as u64, bytes as u64, v) };
        self.barrier(g);
    }

    /// Make shader / transfer writes visible to the host before the submission's fence signals.
    pub fn host_barrier(&mut self, g: &Gpu) {
        self.pending = false;
        self.wrote = (false, false);
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        unsafe {
            g.device.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            )
        };
    }

    pub fn end(&mut self, g: &Gpu) -> Result<()> {
        self.host_barrier(g);
        unsafe { g.device.end_command_buffer(self.cb)? };
        Ok(())
    }

    /// Per-name GPU time (ns, count) of the last submission when profiling.
    pub fn profile(&self, g: &Gpu, into: &mut std::collections::BTreeMap<&'static str, (f64, usize)>) -> Result<()> {
        if let Some((qp, names)) = &self.prof {
            if names.is_empty() {
                return Ok(());
            }
            let mut ts = vec![0u64; names.len() + 1];
            unsafe { g.device.get_query_pool_results(*qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
            for (i, n) in names.iter().enumerate() {
                let e = into.entry(n).or_default();
                e.0 += ts[i + 1].saturating_sub(ts[i]) as f64 * g.ts_period;
                e.1 += 1;
            }
        }
        Ok(())
    }
}

/// Submit `cb` on `queue` signalling `fence`.
pub fn submit(g: &Gpu, queue: vk::Queue, cb: vk::CommandBuffer, fence: vk::Fence) -> Result<()> {
    let cbs = [cb];
    unsafe {
        g.device.reset_fences(&[fence])?;
        g.device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)?;
    }
    Ok(())
}

/// L-027: several command buffers in ONE submission (queue order as listed, one fence). Consecutive
/// command buffers are ordered: `Rec::end` leaves a host barrier and `Rec::begin` arms the first command.
pub fn submit_many(g: &Gpu, queue: vk::Queue, cbs: &[vk::CommandBuffer], fence: vk::Fence) -> Result<()> {
    unsafe {
        g.device.reset_fences(&[fence])?;
        g.device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(cbs)], fence)?;
    }
    Ok(())
}

/// Spin on a fence (low latency hand-offs); falls back to a blocking wait after `spin_us`.
pub fn wait(g: &Gpu, fence: vk::Fence, spin_us: u64) -> Result<()> {
    let t0 = std::time::Instant::now();
    loop {
        match unsafe { g.device.get_fence_status(fence) } {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(e) => bail!("{}: fence status: {e} (device lost?)", g.name),
        }
        if t0.elapsed().as_micros() as u64 > spin_us {
            unsafe { g.device.wait_for_fences(&[fence], true, 120_000_000_000) }.map_err(|e| anyhow!("{}: fence wait: {e}", g.name))?;
            return Ok(());
        }
        std::hint::spin_loop();
    }
}

pub fn fence_done(g: &Gpu, fence: vk::Fence) -> Result<bool> {
    unsafe { g.device.get_fence_status(fence) }.map_err(|e| anyhow!("{}: fence status: {e}", g.name))
}

/// Page-aligned host allocation (for import into both devices). Never freed while the devices live.
pub struct HostMem {
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for HostMem {}
unsafe impl Sync for HostMem {}

impl HostMem {
    pub fn new(bytes: usize) -> Result<HostMem> {
        let bytes = bytes.next_multiple_of(1 << 21);
        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE, -1, 0)
        };
        ensure!(ptr != libc::MAP_FAILED, "mmap of {} MiB failed", bytes >> 20);
        Ok(HostMem { ptr: ptr as *mut u8, bytes })
    }
}

#[cfg(test)]
mod push_layout {
    use super::Push;
    use crate::model::Soa;

    /// Pin the SoA push ABI against the shaders' push_constant blocks: the plane offsets follow `tabs` in mmv6
    /// (beta / lb last), `list` in mmv6_moe_dedup and `acc` in gemm2 / gemm_mmq / gemm_mmq_v5. A silent shift would
    /// hand the offsets to another field with no compile error (garbage bytes, not a crash).
    #[test]
    fn soa_offsets_sit_after_tabs_list_acc() {
        let s = Some(Soa { a: 0x1111, b: 0x2222, c: 0x3333 });
        let at = |p: &Push, off: usize| u32::from_le_bytes(p.0[off..off + 4].try_into().unwrap());
        // mmv6 / tune::mk_push: 6 u64 (48) + 10 u32 (88) + alpha + nmul (96) + tabs (104)
        let base = || {
            Push::new()
                .p(0).p(0).p(0).p(0).p(0).p(0)
                .u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0)
                .f(1.0).u(0).p(0)
        };
        let mmv6 = base().soa(s);
        assert_eq!(mmv6.0.len(), 116, "mmv6 push: tabs then soa_a/b/c");
        assert_eq!((at(&mmv6, 104), at(&mmv6, 108), at(&mmv6, 112)), (0x1111, 0x2222, 0x3333));
        let situ = base().soa(s).f(1.0).f(0.0);
        assert_eq!(situ.0.len(), 124, "mmv6 SITU push: ... soa_a/b/c, beta, lb");
        // mmv6_moe_dedup: ... tabs, beta, lb, items, list, soa_a/b/c
        let dedup = base().f(0.0).f(0.0).p(0).p(0).soa(s);
        assert_eq!(dedup.0.len(), 140, "dedup push: list then soa_a/b/c");
        assert_eq!((at(&dedup, 128), at(&dedup, 132), at(&dedup, 136)), (0x1111, 0x2222, 0x3333));
        // prefill (gemm2 / gemm_mmq / gemm_mmq_v5): 8 u64 + 9 u32, then soa_a/b/c
        let pre = Push::new().p(0).p(0).p(0).p(0).p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).soa(s);
        assert_eq!(pre.0.len(), 112, "prefill push: acc then soa_a/b/c");
        assert_eq!((at(&pre, 100), at(&pre, 104), at(&pre, 108)), (0x1111, 0x2222, 0x3333));
    }

    /// Wave D: gemm_mmq_v5's REGX push puts xq2 immediately after soa_c; a shift would turn the
    /// register-X path into a GPUVM fault rather than a wrong answer.
    #[test]
    fn regx_xq2_sits_after_soa_c() {
        let s = Some(Soa { a: 0x1111, b: 0x2222, c: 0x3333 });
        let p = Push::new().p(0).p(0).p(0).p(0).p(0).p(0).p(0).p(0)
            .u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0).u(0)
            .soa(s).p(0x1122334455667788);
        assert_eq!(p.0.len(), 120, "REGX push: soa_a/b/c then xq2");
        assert_eq!(u64::from_le_bytes(p.0[112..120].try_into().unwrap()), 0x1122334455667788);
    }
}
