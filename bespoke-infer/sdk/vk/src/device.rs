//! Vulkan device: instance, one compute queue, command pool, feature checks. Cribbed from the old engine
//! (`crates/vulkan/src/lib.rs`).

use anyhow::{anyhow, ensure, Context, Result};
use ash::vk;
use std::ffi::CStr;

pub struct Vk {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    /// Native subgroup size (32: RDNA in wave32, 64: GCN).
    pub subgroup_size: u32,
    has_budget: bool,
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
        // Prefer a compute-only family (async compute): it doesn't stall the desktop's graphics ring, and amdgpu's
        // lockup watchdog is 60 s there instead of 10 s (a long prefill submission once reset the gfx ring).
        let fams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let qf = fams
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| fams.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
        // Enable what the engine needs; f16 arithmetic and 8-bit types only where supported (GCN: no
        // shaderFloat16 — its shader build does f16 math in f32).
        let mut s11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut s12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut s13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut sf = vk::PhysicalDeviceFeatures2::default().push_next(&mut s11).push_next(&mut s12).push_next(&mut s13);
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
            .push_next(&mut f13);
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

}
