//! Runtime on top of [`Vk`]: memory arenas addressed by buffer device address (shaders take 64-bit pointers in push
//! constants, no descriptor sets), push-constant-only pipelines with a required subgroup size, and a command recorder
//! that inserts a compute barrier after every dispatch. Cribbed from the old engine (`crates/vulkan/src/rt.rs`).

use crate::device::Vk;
use anyhow::{anyhow, ensure, Result};
use ash::vk;

/// Where an arena's memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// VRAM, host-mapped (resizable BAR): written by memcpy.
    Device,
    /// System RAM visible to the GPU over PCIe (GTT); shaders read it zero-copy.
    Host,
    /// System RAM, CPU-cached: GPU writes, CPU reads (logits).
    Readback,
    /// VRAM without a host mapping (GPU-only scratch).
    DeviceOnly,
}

struct Chunk {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    addr: u64,
    ptr: *mut u8,
    bytes: usize,
    used: usize,
}

/// A sub-allocation: device address plus host mapping.
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    pub addr: u64,
    pub ptr: *mut u8,
    pub bytes: usize,
    /// The buffer and byte offset it lives in (for transfer commands).
    pub buf: vk::Buffer,
    pub off: usize,
}

unsafe impl Send for Slice {}

impl Slice {
    pub fn write<T: Copy>(&self, off_elems: usize, data: &[T]) {
        assert!(!self.ptr.is_null(), "write to a GPU-only slice");
        let n = std::mem::size_of_val(data);
        let off = off_elems * std::mem::size_of::<T>();
        assert!(off + n <= self.bytes, "slice write out of range");
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.ptr.add(off), n) };
    }
    pub fn write_bytes(&self, off: usize, data: &[u8]) {
        assert!(off + data.len() <= self.bytes, "slice write out of range");
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(off), data.len()) };
    }
    pub fn read<T: Copy + Default>(&self, off_elems: usize, n: usize) -> Vec<T> {
        assert!(!self.ptr.is_null(), "read of a GPU-only slice");
        let mut v = vec![T::default(); n];
        let off = off_elems * std::mem::size_of::<T>();
        assert!(off + n * std::mem::size_of::<T>() <= self.bytes);
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(off), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        v
    }
    pub fn zero(&self) {
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.bytes) };
    }
    /// Address of element `i` of `T`.
    pub fn at<T>(&self, i: usize) -> u64 {
        self.addr + (i * std::mem::size_of::<T>()) as u64
    }
}

/// Bump allocator over large chunks of one memory type.
pub struct Arena {
    place: Place,
    chunk_bytes: usize,
    chunks: Vec<Chunk>,
}

const ALIGN: usize = 256;

impl Arena {
    pub fn new(place: Place, chunk_bytes: usize) -> Arena {
        Arena { place, chunk_bytes, chunks: vec![] }
    }

    pub fn used(&self) -> usize {
        self.chunks.iter().map(|c| c.used).sum()
    }

    fn new_chunk(&mut self, vk_: &Vk, bytes: usize) -> Result<()> {
        let d = &vk_.device;
        let info = vk::BufferCreateInfo::default().size(bytes as u64).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        let buf = unsafe { d.create_buffer(&info, None)? };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let want = match self.place {
            Place::Device => vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            Place::Host => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            Place::Readback => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            Place::DeviceOnly => vk::MemoryPropertyFlags::DEVICE_LOCAL,
        };
        // Host: a type without DEVICE_LOCAL (system RAM), so VRAM is left for the device arena.
        let mp = &vk_.mem_props_pub();
        let mt = (0..mp.memory_type_count)
            .find(|&i| {
                let f = mp.memory_types[i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0
                    && f.contains(want)
                    && (matches!(self.place, Place::Device | Place::DeviceOnly) || !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                    && (self.place != Place::DeviceOnly || !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
                    && !f.contains(vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD)
            })
            .ok_or_else(|| anyhow!("no memory type for {:?}", self.place))?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe {
            d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mt).push_next(&mut flags), None)
        }
        .map_err(|e| anyhow!("allocating {} MiB of {:?} memory: {e}", bytes >> 20, self.place))?;
        unsafe { d.bind_buffer_memory(buf, mem, 0)? };
        let ptr = if self.place == Place::DeviceOnly {
            std::ptr::null_mut()
        } else {
            unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8 }
        };
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        self.chunks.push(Chunk { buf, mem, addr, ptr, bytes, used: 0 });
        Ok(())
    }

    pub fn alloc(&mut self, vk_: &Vk, bytes: usize) -> Result<Slice> {
        let bytes = bytes.max(16).next_multiple_of(ALIGN);
        if let Some(c) = self.chunks.last_mut() {
            if c.used + bytes <= c.bytes {
                let ptr = if c.ptr.is_null() { std::ptr::null_mut() } else { unsafe { c.ptr.add(c.used) } };
                let s = Slice { addr: c.addr + c.used as u64, ptr, bytes, buf: c.buf, off: c.used };
                c.used += bytes;
                return Ok(s);
            }
        }
        self.new_chunk(vk_, bytes.max(self.chunk_bytes))?;
        self.alloc(vk_, bytes)
    }

    pub fn free_all(&mut self, vk_: &Vk) {
        for c in self.chunks.drain(..) {
            unsafe {
                if !c.ptr.is_null() {
                    vk_.device.unmap_memory(c.mem);
                }
                vk_.device.destroy_buffer(c.buf, None);
                vk_.device.free_memory(c.mem, None);
            }
        }
    }
}

/// A compute pipeline whose only inputs are push constants (pointers + scalars).
pub struct Pipe {
    pub name: &'static str,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_bytes: u32,
}

impl Vk {
    pub fn mem_props_pub(&self) -> vk::PhysicalDeviceMemoryProperties {
        self.mem_props
    }

    /// Pipeline from SPIR-V; `subgroup` = required subgroup size (0 = driver default).
    pub fn pipe(&self, name: &'static str, spirv: &[u8], push_bytes: u32, subgroup: u32) -> Result<Pipe> {
        ensure!(spirv.len() % 4 == 0, "SPIR-V length");
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let d = &self.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push_bytes)];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)? };
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        if subgroup > 0 {
            stage = stage.push_next(&mut sg).flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|(_, e)| e)?[0];
        unsafe { d.destroy_shader_module(module, None) };
        Ok(Pipe { name, pipeline, layout, push_bytes })
    }
}

/// Little-endian push-constant builder (std430-ish: u64 aligned to 8, 32-bit to 4).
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
    pub fn ptr(mut self, v: u64) -> Push {
        self.align(8);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i(mut self, v: i32) -> Push {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u(self, v: u32) -> Push {
        self.i(v as i32)
    }
    pub fn f(mut self, v: f32) -> Push {
        self.align(4);
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// One command buffer, recorded once per submission; every dispatch is followed by a compute→compute barrier.
pub struct Rec {
    pub cb: vk::CommandBuffer,
    fence: vk::Fence,
    open: bool,
    pub dispatches: usize,
    /// Profiling (BESPOKE_PROF=1): a timestamp after every dispatch, accumulated per pipeline name.
    prof: Option<(vk::QueryPool, Vec<&'static str>, f64)>,
    pub prof_ns: std::collections::BTreeMap<&'static str, (f64, usize)>,
    /// Profiling label overriding the pipeline name for the following dispatches.
    pub tag: Option<&'static str>,
}

impl Rec {
    pub fn new(v: &Vk) -> Result<Rec> {
        let d = &v.device;
        let cb = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(v.pool).command_buffer_count(1))? }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let prof = if std::env::var("BESPOKE_PROF").is_ok_and(|v| v == "1") {
            let qp = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4096), None)? };
            let period = unsafe { v.instance.get_physical_device_properties(v.pdev) }.limits.timestamp_period as f64;
            Some((qp, vec![], period))
        } else {
            None
        };
        Ok(Rec { cb, fence, open: false, dispatches: 0, prof, prof_ns: Default::default(), tag: None })
    }

    pub fn profiling(&self) -> bool {
        self.prof.is_some()
    }

    pub fn begin(&mut self, v: &Vk) -> Result<()> {
        unsafe {
            v.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
            v.device.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        self.open = true;
        self.dispatches = 0;
        if let Some((qp, names, _)) = &mut self.prof {
            names.clear();
            unsafe {
                v.device.cmd_reset_query_pool(self.cb, *qp, 0, 4096);
                v.device.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 0);
            }
        }
        Ok(())
    }

    pub fn dispatch(&mut self, v: &Vk, p: &Pipe, push: &Push, groups: (u32, u32, u32)) {
        debug_assert!(self.open);
        assert!(push.0.len() as u32 <= p.push_bytes, "push constants {} > {}", push.0.len(), p.push_bytes);
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return;
        }
        let d = &v.device;
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            let mut bytes = push.0.clone();
            bytes.resize(p.push_bytes as usize, 0);
            d.cmd_push_constants(self.cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            d.cmd_dispatch(self.cb, groups.0, groups.1, groups.2);
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
            if let Some((qp, names, _)) = &mut self.prof {
                names.push(self.tag.unwrap_or(p.name));
                d.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, names.len() as u32);
            }
        }
        self.dispatches += 1;
    }

    /// Copy `bytes` from `src` to `dst` (transfer on the queue; followed by a barrier for shaders and later copies).
    pub fn copy(&mut self, v: &Vk, src: &Slice, dst: &Slice, bytes: usize) {
        assert!(bytes <= src.bytes && bytes <= dst.bytes, "copy out of range");
        let region = [vk::BufferCopy::default().src_offset(src.off as u64).dst_offset(dst.off as u64).size(bytes as u64)];
        let d = &v.device;
        unsafe {
            d.cmd_copy_buffer(self.cb, src.buf, dst.buf, &region);
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
        self.dispatches += 1;
    }

    /// End, submit, wait.
    pub fn run(&mut self, v: &Vk) -> Result<()> {
        let d = &v.device;
        unsafe {
            // Make shader writes visible to the host mapping.
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(self.cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
            d.end_command_buffer(self.cb)?;
            self.open = false;
            let cbs = [self.cb];
            d.reset_fences(&[self.fence])?;
            d.queue_submit(v.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            if let Some((qp, names, period)) = &self.prof {
                let mut ts = vec![0u64; names.len() + 1];
                d.get_query_pool_results(*qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
                for (i, n) in names.iter().enumerate() {
                    let e = self.prof_ns.entry(n).or_default();
                    e.0 += (ts[i + 1] - ts[i]) as f64 * period;
                    e.1 += 1;
                }
            }
        }
        Ok(())
    }
}
