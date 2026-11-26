//! Vulkan runtime for Bespoke-Infer (cherry: RX 6900 XT, aux1: RX 580s), via ash. First version: correctness
//! reference (host-visible buffers, synchronous dispatch). Shaders in `shaders/*.comp`, compiled to SPIR-V by build.rs.

use anyhow::{anyhow, ensure, Context, Result};
use ash::vk;
use std::ffi::CStr;

pub mod rt;
pub mod bench;
pub mod sage;

pub mod spirv {
    include!(concat!(env!("OUT_DIR"), "/spirv.rs"));
}

pub struct Vk {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    /// Native subgroup size (32: RDNA in wave32, 64: GCN).
    pub subgroup_size: u32,
    has_budget: bool,
}

pub struct Buffer {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub bytes: usize,
    ptr: *mut u8,
}

pub struct Kernel {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    n_buffers: u32,
}

impl Vk {
    /// Open the first physical device whose name contains `name_filter` (e.g. "6900", "580"); "580#1" picks the
    /// second match (identical cards).
    pub fn new(name_filter: &str) -> Result<Vk> {
        let (name_filter, nth) = match name_filter.split_once('#') {
            Some((n, i)) => (n, i.parse::<usize>().context("device index after '#'")?),
            None => (name_filter, 0),
        };
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)? };
        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let (pdev, name) = pdevs
            .into_iter()
            .map(|p| {
                let props = unsafe { instance.get_physical_device_properties(p) };
                let n = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
                (p, n)
            })
            .filter(|(_, n)| n.contains(name_filter))
            .nth(nth)
            .ok_or_else(|| anyhow!("no Vulkan device matching {name_filter:?} #{nth}"))?;
        let qf = unsafe { instance.get_physical_device_queue_family_properties(pdev) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
        // Enable what the engine needs; f16 arithmetic and 8-bit types only where supported (GCN: no
        // shaderFloat16 — its shader build does f16 math in f32).
        let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
        // KHR_cooperative_matrix: the mfma path for attention and GEMM on RDNA2. Off unless the device
        // exposes it, so older GPUs keep the plain-FMA shader builds.
        let mut scm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut sf = vk::PhysicalDeviceFeatures2::default().push_next(&mut s11).push_next(&mut s12).push_next(&mut s13).push_next(&mut scm);
        unsafe { instance.get_physical_device_features2(pdev, &mut sf) };
        let core_s = sf.features;
        ensure!(
            s12.buffer_device_address != 0 && s11.storage_buffer16_bit_access != 0 && core_s.shader_int64 != 0 && core_s.shader_int16 != 0,
            "{name}: needs bufferDeviceAddress, storageBuffer16BitAccess, shaderInt64, shaderInt16"
        );
        ensure!(s13.subgroup_size_control != 0 && s13.compute_full_subgroups != 0, "{name}: needs subgroup size control");
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(s12.shader_float16 != 0)
            .shader_int8(s12.shader_int8 != 0)
            .buffer_device_address(true)
            .storage_buffer8_bit_access(s12.storage_buffer8_bit_access != 0);
        let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(scm.cooperative_matrix != 0);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .shader_integer_dot_product(s13.shader_integer_dot_product != 0);
        let core = vk::PhysicalDeviceFeatures::default().shader_int16(true).shader_int64(true);
        let dev_exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        let has_budget = dev_exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == c"VK_EXT_memory_budget");
        let ext_names = [c"VK_EXT_memory_budget".as_ptr()];
        let info = vk::DeviceCreateInfo::default()
            .enabled_extension_names(if has_budget { &ext_names[..] } else { &[] })
            .queue_create_infos(&qinfo)
            .enabled_features(&core)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut fcm);
        let device = unsafe { instance.create_device(pdev, &info, None)? };
        let queue = unsafe { device.get_device_queue(qf, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        let has_pci = exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == c"VK_EXT_pci_bus_info");
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
        if has_pci {
            props2 = props2.push_next(&mut pci);
        }
        unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        let name = if has_pci { format!("{name} [pci {:02x}:{:02x}.{}]", pci.pci_bus, pci.pci_device, pci.pci_function) } else { name };
        // Prefer 32 where the device allows it (RDNA), else its only size (GCN: 64).
        let subgroup_size = if sg.min_subgroup_size <= 32 { 32 } else { sg.min_subgroup_size };
        Ok(Vk { _entry: entry, instance, pdev, device, queue, pool, mem_props, name, subgroup_size, has_budget })
    }

    /// (usage, budget) of the largest device-local heap (VK_EXT_memory_budget), if available.
    pub fn device_heap_usage(&self) -> Option<(u64, u64)> {
        if !self.has_budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pdev, &mut p2) };
        let mp = p2.memory_properties;
        let i = (0..mp.memory_heap_count as usize)
            .filter(|&i| mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|&i| mp.memory_heaps[i].size)?;
        Some((b.heap_usage[i], b.heap_budget[i]))
    }

    pub fn mem_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .ok_or_else(|| anyhow!("no memory type with {flags:?}"))
    }

    /// A host-visible, coherent storage buffer, mapped.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer> {
        let bytes = bytes.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        let buf = unsafe { self.device.create_buffer(&info, None)? };
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        let mt = self.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let mem = unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt), None)? };
        unsafe { self.device.bind_buffer_memory(buf, mem, 0)? };
        let ptr = unsafe { self.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? } as *mut u8;
        Ok(Buffer { buf, mem, bytes, ptr })
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buffer> {
        let n = std::mem::size_of_val(data);
        let b = self.buffer(n)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.ptr, n) };
        Ok(b)
    }

    pub fn download<T: Copy + Default>(&self, b: &Buffer, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        assert!(n * std::mem::size_of::<T>() <= b.bytes);
        unsafe { std::ptr::copy_nonoverlapping(b.ptr, v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        v
    }

    pub fn free(&self, b: Buffer) {
        unsafe {
            self.device.unmap_memory(b.mem);
            self.device.destroy_buffer(b.buf, None);
            self.device.free_memory(b.mem, None);
        }
    }

    /// A compute kernel from SPIR-V with `n_buffers` storage buffers (bindings 0..n) and `push_bytes` of constants.
    pub fn kernel(&self, spirv: &[u8], n_buffers: u32, push_bytes: u32) -> Result<Kernel> {
        ensure!(spirv.len() % 4 == 0, "SPIR-V length");
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..n_buffers)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? };
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        let sls = [set_layout];
        let mut li = vk::PipelineLayoutCreateInfo::default().set_layouts(&sls);
        if push_bytes > 0 {
            li = li.push_constant_ranges(&ranges);
        }
        let layout = unsafe { self.device.create_pipeline_layout(&li, None)? };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { self.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|(_, e)| e)?[0];
        unsafe { self.device.destroy_shader_module(module, None) };
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(n_buffers.max(1) * 64)];
        let pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(64).pool_sizes(&sizes).flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                None,
            )?
        };
        Ok(Kernel { pipeline, layout, set_layout, pool, n_buffers })
    }

    /// Run `k` once over `groups` workgroups and wait for it.
    pub fn dispatch(&self, k: &Kernel, buffers: &[&Buffer], push: &[u8], groups: (u32, u32, u32)) -> Result<()> {
        ensure!(buffers.len() as u32 == k.n_buffers, "kernel takes {} buffers", k.n_buffers);
        let d = &self.device;
        let sls = [k.set_layout];
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(k.pool).set_layouts(&sls))? }[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            buffers.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(vk::WHOLE_SIZE)]).collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        let cb = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))? }[0];
        unsafe {
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, k.layout, 0, &[set], &[]);
            if !push.is_empty() {
                d.cmd_push_constants(cb, k.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(cb, groups.0, groups.1, groups.2);
            d.end_command_buffer(cb)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cbs = [cb];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &cbs);
            d.free_descriptor_sets(k.pool, &[set])?;
        }
        Ok(())
    }

    /// EXL3 inner weight Ŵ [in, out] as f16 bits, decoded on the GPU (reference shader).
    pub fn exl3_reconstruct(&self, k: &Kernel, lin: &bespoke_exl3::Linear) -> Result<Vec<u16>> {
        let (kk, n, words) = (lin.in_features, lin.out_features, lin.bits.words());
        let tw = self.upload(&lin.trellis[..])?;
        let out = self.buffer(kk * n * 2)?;
        let (ka, half_k) = match lin.bits {
            bespoke_exl3::Bits::Int(k) => (k as i32, 0),
            bespoke_exl3::Bits::Half(ka) => (ka as i32, 1),
        };
        let cb = match lin.codebook {
            bespoke_exl3::Codebook::Plain => 0,
            bespoke_exl3::Codebook::Mcg => 1,
            bespoke_exl3::Codebook::Mul1 => 2,
        };
        let push: Vec<u8> = [kk as i32, n as i32, words as i32, ka, half_k, cb].iter().flat_map(|v| v.to_le_bytes()).collect();
        self.dispatch(k, &[&tw, &out], &push, (((kk / 16) * (n / 16)) as u32, 1, 1))?;
        let r = self.download::<u16>(&out, kk * n);
        self.free(tw);
        self.free(out);
        Ok(r)
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
