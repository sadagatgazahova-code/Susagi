//! Native Vulkan 1.1+ 2D Graphics Backend for Usagi (Desktop & Android).
//!
//! Zero OpenGL. All rendering, offscreen render targets, textures, blend modes,
//! scissor clipping, GPU->CPU readback, and custom post-process shaders run
//! directly on Vulkan via `ash`.

pub mod shader_compiler;

use crate::backend::types::{BlendMode, Color, Image, Rectangle, TextureFilter, Vector2};
use ash::vk;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use shader_compiler::{CompiledShader, MAX_USER_UBO_BYTES, UniformSlot};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

const BUILTIN_VERT_SPV: &[u8] = include_bytes!("../../../shaders/vk_2d.vert.spv");
const BUILTIN_FRAG_SPV: &[u8] = include_bytes!("../../../shaders/vk_2d.frag.spv");

const MAX_FRAMES_IN_FLIGHT: usize = 2;
const INITIAL_VERTEX_CAPACITY: usize = 65_536;
const INITIAL_INDEX_CAPACITY: usize = 131_072;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex2D {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PushConstants {
    inv_viewport: [f32; 2],
}

/// Shared Vulkan device state owned by `Arc` so textures, render targets, fonts,
/// and shaders can cleanly manage and destroy their GPU resources.
pub struct VkCore {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub graphics_queue: vk::Queue,
    pub graphics_queue_family: u32,
    pub queue_lock: Mutex<()>,
    pub command_pool: Mutex<vk::CommandPool>,
    pub descriptor_pool: Mutex<vk::DescriptorPool>,
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub sampler_nearest: vk::Sampler,
    pub sampler_linear: vk::Sampler,
    pub rt_render_pass_clear: vk::RenderPass,
    pub rt_render_pass_load: vk::RenderPass,
    pub rt_pipelines: PipelineSet,
    pub white_image: vk::Image,
    pub white_memory: vk::DeviceMemory,
    pub white_view: vk::ImageView,
    pub white_descriptor_set: vk::DescriptorSet,
    pub dummy_ubo_buffer: vk::Buffer,
    pub dummy_ubo_memory: vk::DeviceMemory,
    pub max_image_dimension_2d: u32,
    pub device_name: String,
    /// Dedicated staging vertex/index buffer for offscreen RenderTexture draws.
    pub offscreen_cmd: Mutex<OffscreenSubmission>,
}

pub struct OffscreenSubmission {
    pub cmd_buf: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub vbo: DynamicBuffer,
    pub ibo: DynamicBuffer,
}

#[derive(Clone, Copy)]
pub struct PipelineSet {
    pub alpha: vk::Pipeline,
    pub rt_opaque_alpha: vk::Pipeline,
    pub additive: vk::Pipeline,
}

impl PipelineSet {
    pub fn get(&self, mode: BlendMode) -> vk::Pipeline {
        match mode {
            BlendMode::Alpha => self.alpha,
            BlendMode::RtOpaqueAlpha => self.rt_opaque_alpha,
            BlendMode::Additive => self.additive,
        }
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.alpha, None);
            device.destroy_pipeline(self.rt_opaque_alpha, None);
            device.destroy_pipeline(self.additive, None);
        }
    }
}

pub struct DynamicBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub mapped: *mut u8,
    pub capacity_bytes: usize,
}

// SAFETY: DynamicBuffer is always accessed under a Mutex or exclusively on the render thread.
unsafe impl Send for DynamicBuffer {}
unsafe impl Sync for DynamicBuffer {}

impl DynamicBuffer {
    pub unsafe fn create(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        capacity_bytes: usize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, String> {
        let cap = capacity_bytes.max(256);
        let (buffer, memory) = create_buffer_raw(
            instance,
            phys,
            device,
            cap as vk::DeviceSize,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mapped = unsafe {
            device
                .map_memory(memory, 0, cap as vk::DeviceSize, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("vkMapMemory: {e:?}"))? as *mut u8
        };
        Ok(Self {
            buffer,
            memory,
            mapped,
            capacity_bytes: cap,
        })
    }

    pub unsafe fn upload_slice<T: Copy>(
        &mut self,
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        device: &ash::Device,
        data: &[T],
        usage: vk::BufferUsageFlags,
    ) -> Result<(), String> {
        let needed = std::mem::size_of_val(data);
        if needed == 0 {
            return Ok(());
        }
        if needed > self.capacity_bytes {
            let new_cap = (needed * 2).next_power_of_two();
            unsafe { self.destroy(device) };
            *self = unsafe { Self::create(instance, phys, device, new_cap, usage)? };
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.mapped, needed);
        }
        Ok(())
    }

    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        if self.buffer != vk::Buffer::null() {
            unsafe {
                device.unmap_memory(self.memory);
                device.destroy_buffer(self.buffer, None);
                device.free_memory(self.memory, None);
            }
            self.buffer = vk::Buffer::null();
            self.memory = vk::DeviceMemory::null();
            self.mapped = std::ptr::null_mut();
            self.capacity_bytes = 0;
        }
    }
}

impl VkCore {
    /// Creates a Vulkan instance + physical/logical device.
    /// When `display_handle` is `Some`, enables the platform's WSI surface
    /// extensions (X11/Wayland/Android/Win32/Metal) and `VK_KHR_swapchain`.
    /// When `None`, runs in pure headless Vulkan compute/offscreen mode.
    pub fn new(display_handle: Option<RawDisplayHandle>) -> Result<Arc<Self>, String> {
        let entry = unsafe {
            ash::Entry::load().map_err(|e| format!("failed to load libvulkan: {e}"))?
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"Usagi")
            .application_version(vk::make_api_version(0, 2, 0, 0))
            .engine_name(c"Usagi Vulkan Engine")
            .engine_version(vk::make_api_version(0, 2, 0, 0))
            .api_version(vk::API_VERSION_1_1);

        let mut instance_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if let Some(dh) = display_handle {
            let required = ash_window::enumerate_required_extensions(dh)
                .map_err(|e| format!("enumerate_required_extensions: {e:?}"))?;
            instance_exts.extend_from_slice(required);
        }
        #[cfg(target_os = "macos")]
        {
            instance_exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }

        #[allow(unused_mut)]
        let mut create_flags = vk::InstanceCreateFlags::empty();
        #[cfg(target_os = "macos")]
        {
            create_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&instance_exts)
            .flags(create_flags);

        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?
        };

        let phys_devices = unsafe {
            instance
                .enumerate_physical_devices()
                .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?
        };
        if phys_devices.is_empty() {
            return Err("no Vulkan physical devices found".into());
        }

        let mut best: Option<(i32, vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
        for &pd in &phys_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let qprops = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(qf) = qprops
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            else {
                continue;
            };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 400,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 300,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
                vk::PhysicalDeviceType::CPU => 100,
                _ => 50,
            };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, qf as u32, props));
            }
        }

        let (_, physical_device, graphics_queue_family, props) =
            best.ok_or_else(|| "no Vulkan device with graphics queue family".to_string())?;

        let device_name = unsafe {
            CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        let max_image_dimension_2d = props.limits.max_image_dimension2_d;

        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&queue_priorities);

        let mut device_exts: Vec<*const std::ffi::c_char> = Vec::new();
        if display_handle.is_some() {
            device_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&device_exts);

        let device = unsafe {
            instance
                .create_device(physical_device, &device_info, None)
                .map_err(|e| format!("vkCreateDevice failed: {e:?}"))?
        };
        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("vkCreateCommandPool: {e:?}"))?
        };

        // Descriptor pool sized generously for sprite sheets, fonts, RTs, and shaders.
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 512,
            },
        ];
        let desc_pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(512)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .create_descriptor_pool(&desc_pool_info, None)
                .map_err(|e| format!("vkCreateDescriptorPool: {e:?}"))?
        };

        // Unified DescriptorSetLayout (matches both vk_2d.frag and naga-compiled user shaders):
        // binding 0: sampled image (_usagi_tex0)
        // binding 1: sampler (_usagi_smp0)
        // binding 2: uniform buffer (user shader uniforms or dummy buffer)
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::VERTEX),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let descriptor_set_layout = unsafe {
            device
                .create_descriptor_set_layout(&dsl_info, None)
                .map_err(|e| format!("vkCreateDescriptorSetLayout: {e:?}"))?
        };

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(std::mem::size_of::<PushConstants>() as u32);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&pl_info, None)
                .map_err(|e| format!("vkCreatePipelineLayout: {e:?}"))?
        };

        let sampler_nearest = create_sampler(&device, vk::Filter::NEAREST)?;
        let sampler_linear = create_sampler(&device, vk::Filter::LINEAR)?;

        let rt_render_pass_clear = create_render_pass(
            &device,
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;
        let rt_render_pass_load = create_render_pass(
            &device,
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::LOAD,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )?;

        let vert_words = shader_compiler::bytes_to_u32_vec(BUILTIN_VERT_SPV)?;
        let frag_words = shader_compiler::bytes_to_u32_vec(BUILTIN_FRAG_SPV)?;
        let rt_pipelines = create_builtin_pipelines(
            &device,
            pipeline_layout,
            rt_render_pass_clear,
            &vert_words,
            &frag_words,
        )?;

        let (dummy_ubo_buffer, dummy_ubo_memory) = create_buffer_raw(
            &instance,
            physical_device,
            &device,
            64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        // 1x1 solid white texture for untextured 2D geometry
        let (white_image, white_memory, white_view) = create_image_and_upload(
            &instance,
            physical_device,
            &device,
            graphics_queue,
            command_pool,
            1,
            1,
            &[255, 255, 255, 255],
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let white_descriptor_set = allocate_and_write_descriptor_set(
            &device,
            descriptor_pool,
            descriptor_set_layout,
            white_view,
            sampler_nearest,
            dummy_ubo_buffer,
            64,
        )?;

        // Offscreen submission resources
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe {
            device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("allocate offscreen cmd: {e:?}"))?[0]
        };
        let fence = unsafe {
            device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create offscreen fence: {e:?}"))?
        };
        let vbo = unsafe {
            DynamicBuffer::create(
                &instance,
                physical_device,
                &device,
                INITIAL_VERTEX_CAPACITY * std::mem::size_of::<Vertex2D>(),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?
        };
        let ibo = unsafe {
            DynamicBuffer::create(
                &instance,
                physical_device,
                &device,
                INITIAL_INDEX_CAPACITY * std::mem::size_of::<u32>(),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?
        };

        Ok(Arc::new(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            graphics_queue,
            graphics_queue_family,
            queue_lock: Mutex::new(()),
            command_pool: Mutex::new(command_pool),
            descriptor_pool: Mutex::new(descriptor_pool),
            descriptor_set_layout,
            pipeline_layout,
            sampler_nearest,
            sampler_linear,
            rt_render_pass_clear,
            rt_render_pass_load,
            rt_pipelines,
            white_image,
            white_memory,
            white_view,
            white_descriptor_set,
            dummy_ubo_buffer,
            dummy_ubo_memory,
            max_image_dimension_2d,
            device_name,
            offscreen_cmd: Mutex::new(OffscreenSubmission {
                cmd_buf,
                fence,
                vbo,
                ibo,
            }),
        }))
    }

    pub fn upload_texture(self: &Arc<Self>, image: &Image) -> Result<Texture2D, String> {
        let w = image.width.max(1) as u32;
        let h = image.height.max(1) as u32;
        let rgba = image.to_rgba_bytes();
        let pool = *self.command_pool.lock().unwrap();
        let _ql = self.queue_lock.lock().unwrap();
        let (vk_image, memory, view) = create_image_and_upload(
            &self.instance,
            self.physical_device,
            &self.device,
            self.graphics_queue,
            pool,
            w,
            h,
            &rgba,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let dpool = *self.descriptor_pool.lock().unwrap();
        let descriptor_set = allocate_and_write_descriptor_set(
            &self.device,
            dpool,
            self.descriptor_set_layout,
            view,
            self.sampler_nearest,
            self.dummy_ubo_buffer,
            64,
        )?;
        Ok(Texture2D {
            core: Arc::clone(self),
            image: vk_image,
            memory,
            view,
            descriptor_set,
            width: w as i32,
            height: h as i32,
            owns_image: true,
        })
    }

    pub fn create_render_texture(
        self: &Arc<Self>,
        width: u32,
        height: u32,
    ) -> Result<RenderTexture2D, String> {
        let w = width.max(1);
        let h = height.max(1);
        let (vk_image, memory, view) = create_render_target_image(
            &self.instance,
            self.physical_device,
            &self.device,
            self.graphics_queue,
            *self.command_pool.lock().unwrap(),
            w,
            h,
        )?;
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(self.rt_render_pass_clear)
            .attachments(std::slice::from_ref(&view))
            .width(w)
            .height(h)
            .layers(1);
        let framebuffer = unsafe {
            self.device
                .create_framebuffer(&fb_info, None)
                .map_err(|e| format!("vkCreateFramebuffer (RT): {e:?}"))?
        };
        let dpool = *self.descriptor_pool.lock().unwrap();
        let descriptor_set = allocate_and_write_descriptor_set(
            &self.device,
            dpool,
            self.descriptor_set_layout,
            view,
            self.sampler_nearest,
            self.dummy_ubo_buffer,
            64,
        )?;
        let texture = Texture2D {
            core: Arc::clone(self),
            image: vk_image,
            memory,
            view,
            descriptor_set,
            width: w as i32,
            height: h as i32,
            owns_image: false, // RenderTexture2D destroys framebuffer + image together
        };
        Ok(RenderTexture2D {
            core: Arc::clone(self),
            framebuffer,
            texture,
            width: w,
            height: h,
        })
    }

    pub fn create_shader(
        self: &Arc<Self>,
        vs_src: Option<&str>,
        fs_src: Option<&str>,
        swapchain_render_pass: Option<vk::RenderPass>,
    ) -> Result<Shader, String> {
        let fs_bytes = fs_src
            .ok_or_else(|| "fragment shader source is required".to_string())?
            .as_bytes();
        let compiled: CompiledShader = shader_compiler::compile_fragment_shader(fs_bytes)?;
        let vert_spirv = match vs_src {
            Some(vs) => shader_compiler::compile_vertex_shader(vs.as_bytes())?,
            None => shader_compiler::bytes_to_u32_vec(BUILTIN_VERT_SPV)?,
        };

        let ubo_size = compiled.ubo_size.clamp(16, MAX_USER_UBO_BYTES);
        let (ubo_buffer, ubo_memory) = create_buffer_raw(
            &self.instance,
            self.physical_device,
            &self.device,
            ubo_size as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ubo_mapped = unsafe {
            let ptr = self
                .device
                .map_memory(
                    ubo_memory,
                    0,
                    ubo_size as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("map shader UBO: {e:?}"))? as *mut u8;
            std::ptr::write_bytes(ptr, 0, ubo_size);
            ptr
        };

        let dpool = *self.descriptor_pool.lock().unwrap();
        let descriptor_set = allocate_and_write_descriptor_set(
            &self.device,
            dpool,
            self.descriptor_set_layout,
            self.white_view,
            self.sampler_nearest,
            ubo_buffer,
            ubo_size as vk::DeviceSize,
        )?;

        let rt_pipeline = create_graphics_pipeline(
            &self.device,
            self.pipeline_layout,
            self.rt_render_pass_clear,
            &vert_spirv,
            &compiled.spirv,
            BlendMode::Alpha,
        )?;

        let swapchain_pipeline = match swapchain_render_pass {
            Some(rp) => Some((
                rp,
                create_graphics_pipeline(
                    &self.device,
                    self.pipeline_layout,
                    rp,
                    &vert_spirv,
                    &compiled.spirv,
                    BlendMode::Alpha,
                )?,
            )),
            None => None,
        };

        let mut uniform_names: Vec<String> = compiled.uniforms.keys().cloned().collect();
        uniform_names.sort();
        let mut location_by_name = HashMap::new();
        let mut slots = Vec::new();
        for (idx, name) in uniform_names.into_iter().enumerate() {
            if let Some(&slot) = compiled.uniforms.get(&name) {
                location_by_name.insert(name, idx as i32);
                slots.push(slot);
            }
        }

        Ok(Shader {
            core: Arc::clone(self),
            vert_spirv,
            frag_spirv: compiled.spirv,
            rt_pipeline,
            swapchain_pipeline: Mutex::new(swapchain_pipeline),
            ubo_buffer,
            ubo_memory,
            ubo_mapped,
            ubo_size,
            descriptor_set,
            location_by_name,
            slots,
            valid: true,
        })
    }

    /// Executes a recorded batch list against an offscreen `RenderTexture2D`.
    pub fn submit_offscreen(&self, rt: &RenderTexture2D, list: &DrawBatchList) -> Result<(), String> {
        let mut sub = self.offscreen_cmd.lock().unwrap();
        unsafe {
            sub.vbo.upload_slice(
                &self.instance,
                self.physical_device,
                &self.device,
                &list.vertices,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            sub.ibo.upload_slice(
                &self.instance,
                self.physical_device,
                &self.device,
                &list.indices,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;

            self.device
                .reset_command_buffer(sub.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset offscreen cmd: {e:?}"))?;
            self.device
                .reset_fences(std::slice::from_ref(&sub.fence))
                .map_err(|e| format!("reset offscreen fence: {e:?}"))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(sub.cmd_buf, &begin)
                .map_err(|e| format!("begin offscreen cmd: {e:?}"))?;

            let rp = if list.clear_color.is_some() {
                self.rt_render_pass_clear
            } else {
                self.rt_render_pass_load
            };
            let cc = list.clear_color.unwrap_or(Color::BLACK).to_f32_array();
            let clear_val = vk::ClearValue {
                color: vk::ClearColorValue { float32: cc },
            };
            let extent = vk::Extent2D {
                width: rt.width,
                height: rt.height,
            };
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(rp)
                .framebuffer(rt.framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(std::slice::from_ref(&clear_val));

            self.device
                .cmd_begin_render_pass(sub.cmd_buf, &rp_begin, vk::SubpassContents::INLINE);

            record_batches(
                self,
                sub.cmd_buf,
                extent,
                &self.rt_pipelines,
                None,
                sub.vbo.buffer,
                sub.ibo.buffer,
                list,
            );

            self.device.cmd_end_render_pass(sub.cmd_buf);
            self.device
                .end_command_buffer(sub.cmd_buf)
                .map_err(|e| format!("end offscreen cmd: {e:?}"))?;

            let _ql = self.queue_lock.lock().unwrap();
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&sub.cmd_buf));
            self.device
                .queue_submit(self.graphics_queue, std::slice::from_ref(&submit), sub.fence)
                .map_err(|e| format!("queue_submit offscreen: {e:?}"))?;
            self.device
                .wait_for_fences(std::slice::from_ref(&sub.fence), true, u64::MAX)
                .map_err(|e| format!("wait_for_fences offscreen: {e:?}"))?;
        }
        Ok(())
    }
}

impl Drop for VkCore {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            {
                let mut sub = self.offscreen_cmd.lock().unwrap();
                sub.vbo.destroy(&self.device);
                sub.ibo.destroy(&self.device);
                self.device.destroy_fence(sub.fence, None);
            }
            self.rt_pipelines.destroy(&self.device);
            self.device.destroy_render_pass(self.rt_render_pass_clear, None);
            self.device.destroy_render_pass(self.rt_render_pass_load, None);
            self.device.destroy_image_view(self.white_view, None);
            self.device.destroy_image(self.white_image, None);
            self.device.free_memory(self.white_memory, None);
            self.device.destroy_buffer(self.dummy_ubo_buffer, None);
            self.device.free_memory(self.dummy_ubo_memory, None);
            self.device.destroy_sampler(self.sampler_nearest, None);
            self.device.destroy_sampler(self.sampler_linear, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            let dpool = *self.descriptor_pool.lock().unwrap();
            self.device.destroy_descriptor_pool(dpool, None);
            let cpool = *self.command_pool.lock().unwrap();
            self.device.destroy_command_pool(cpool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Swapchain + surface presentation state. Destroyed and recreated on resize
/// or Android `TermWindow`/`InitWindow` without disturbing game state.
pub struct VkSwapchain {
    pub core: Arc<VkCore>,
    pub surface_loader: ash::khr::surface::Instance,
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub vsync: bool,
    pub images: Vec<vk::Image>,
    pub image_views: Vec<vk::ImageView>,
    pub render_pass: vk::RenderPass,
    pub framebuffers: Vec<vk::Framebuffer>,
    pub pipelines: PipelineSet,
    pub frames: Vec<FrameSync>,
    pub current_frame: usize,
}

pub struct FrameSync {
    pub cmd_buf: vk::CommandBuffer,
    pub image_available: vk::Semaphore,
    pub render_finished: vk::Semaphore,
    pub in_flight: vk::Fence,
    pub vbo: DynamicBuffer,
    pub ibo: DynamicBuffer,
}

impl VkSwapchain {
    pub fn new(
        core: Arc<VkCore>,
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
        width: u32,
        height: u32,
        vsync: bool,
    ) -> Result<Self, String> {
        let surface_loader = ash::khr::surface::Instance::new(&core._entry, &core.instance);
        let swapchain_loader = ash::khr::swapchain::Device::new(&core.instance, &core.device);

        let surface = unsafe {
            ash_window::create_surface(
                &core._entry,
                &core.instance,
                display_handle,
                window_handle,
                None,
            )
            .map_err(|e| format!("create_surface failed: {e:?}"))?
        };

        let mut sc = Self {
            core,
            surface_loader,
            swapchain_loader,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            format: vk::Format::B8G8R8A8_UNORM,
            extent: vk::Extent2D {
                width: width.max(1),
                height: height.max(1),
            },
            vsync,
            images: Vec::new(),
            image_views: Vec::new(),
            render_pass: vk::RenderPass::null(),
            framebuffers: Vec::new(),
            pipelines: PipelineSet {
                alpha: vk::Pipeline::null(),
                rt_opaque_alpha: vk::Pipeline::null(),
                additive: vk::Pipeline::null(),
            },
            frames: Vec::new(),
            current_frame: 0,
        };
        sc.build_swapchain_objects(width, height)?;
        sc.build_frame_syncs()?;
        Ok(sc)
    }

    fn build_swapchain_objects(&mut self, width: u32, height: u32) -> Result<(), String> {
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.core.physical_device, self.surface)
                .map_err(|e| format!("get_surface_capabilities: {e:?}"))?
        };
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(self.core.physical_device, self.surface)
                .map_err(|e| format!("get_surface_formats: {e:?}"))?
        };
        let present_modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(self.core.physical_device, self.surface)
                .map_err(|e| format!("get_present_modes: {e:?}"))?
        };

        // Pick linear UNORM so pixel-art RGB values pass through bit-exact.
        let chosen_format = formats
            .iter()
            .copied()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM
            })
            .unwrap_or(formats[0]);

        let present_mode = if self.vsync {
            vk::PresentModeKHR::FIFO
        } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.width > 0 {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width
                    .max(1)
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height
                    .max(1)
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 && image_count > caps.max_image_count {
            image_count = caps.max_image_count;
        }

        // Android surfaces often support OPAQUE or INHERIT composite alpha.
        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::INHERIT)
        {
            vk::CompositeAlphaFlagsKHR::INHERIT
        } else {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        };

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(chosen_format.format)
            .image_color_space(chosen_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true);

        let swapchain = unsafe {
            self.swapchain_loader
                .create_swapchain(&sc_info, None)
                .map_err(|e| format!("vkCreateSwapchainKHR: {e:?}"))?
        };
        let images = unsafe {
            self.swapchain_loader
                .get_swapchain_images(swapchain)
                .map_err(|e| format!("get_swapchain_images: {e:?}"))?
        };

        let mut image_views = Vec::with_capacity(images.len());
        for &img in &images {
            let iv_info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(chosen_format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let iv = unsafe {
                self.core
                    .device
                    .create_image_view(&iv_info, None)
                    .map_err(|e| format!("create_image_view swapchain: {e:?}"))?
            };
            image_views.push(iv);
        }

        let render_pass = create_render_pass(
            &self.core.device,
            chosen_format.format,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::PRESENT_SRC_KHR,
        )?;

        let mut framebuffers = Vec::with_capacity(image_views.len());
        for &iv in &image_views {
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(std::slice::from_ref(&iv))
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            let fb = unsafe {
                self.core
                    .device
                    .create_framebuffer(&fb_info, None)
                    .map_err(|e| format!("create_framebuffer swapchain: {e:?}"))?
            };
            framebuffers.push(fb);
        }

        let vert_words = shader_compiler::bytes_to_u32_vec(BUILTIN_VERT_SPV)?;
        let frag_words = shader_compiler::bytes_to_u32_vec(BUILTIN_FRAG_SPV)?;
        let pipelines = create_builtin_pipelines(
            &self.core.device,
            self.core.pipeline_layout,
            render_pass,
            &vert_words,
            &frag_words,
        )?;

        self.swapchain = swapchain;
        self.format = chosen_format.format;
        self.extent = extent;
        self.images = images;
        self.image_views = image_views;
        self.render_pass = render_pass;
        self.framebuffers = framebuffers;
        self.pipelines = pipelines;
        Ok(())
    }

    fn build_frame_syncs(&mut self) -> Result<(), String> {
        let pool = *self.core.command_pool.lock().unwrap();
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let cmds = unsafe {
            self.core
                .device
                .allocate_command_buffers(&alloc)
                .map_err(|e| format!("allocate frame cmds: {e:?}"))?
        };
        let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for cmd_buf in cmds {
            let image_available = unsafe {
                self.core
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .map_err(|e| format!("create_semaphore: {e:?}"))?
            };
            let render_finished = unsafe {
                self.core
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .map_err(|e| format!("create_semaphore: {e:?}"))?
            };
            let in_flight = unsafe {
                self.core
                    .device
                    .create_fence(
                        &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                        None,
                    )
                    .map_err(|e| format!("create_fence: {e:?}"))?
            };
            let vbo = unsafe {
                DynamicBuffer::create(
                    &self.core.instance,
                    self.core.physical_device,
                    &self.core.device,
                    INITIAL_VERTEX_CAPACITY * std::mem::size_of::<Vertex2D>(),
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?
            };
            let ibo = unsafe {
                DynamicBuffer::create(
                    &self.core.instance,
                    self.core.physical_device,
                    &self.core.device,
                    INITIAL_INDEX_CAPACITY * std::mem::size_of::<u32>(),
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )?
            };
            frames.push(FrameSync {
                cmd_buf,
                image_available,
                render_finished,
                in_flight,
                vbo,
                ibo,
            });
        }
        self.frames = frames;
        Ok(())
    }

    fn destroy_swapchain_objects(&mut self) {
        unsafe {
            let _ = self.core.device.device_wait_idle();
            if self.pipelines.alpha != vk::Pipeline::null() {
                self.pipelines.destroy(&self.core.device);
                self.pipelines = PipelineSet {
                    alpha: vk::Pipeline::null(),
                    rt_opaque_alpha: vk::Pipeline::null(),
                    additive: vk::Pipeline::null(),
                };
            }
            for fb in self.framebuffers.drain(..) {
                self.core.device.destroy_framebuffer(fb, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                self.core.device.destroy_render_pass(self.render_pass, None);
                self.render_pass = vk::RenderPass::null();
            }
            for iv in self.image_views.drain(..) {
                self.core.device.destroy_image_view(iv, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader.destroy_swapchain(self.swapchain, None);
                self.swapchain = vk::SwapchainKHR::null();
            }
            self.images.clear();
        }
    }

    pub fn recreate(&mut self, width: u32, height: u32) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.destroy_swapchain_objects();
        self.build_swapchain_objects(width, height)
    }

    /// Presents a recorded frame batch list to the Vulkan swapchain.
    pub fn submit_and_present(
        &mut self,
        list: &DrawBatchList,
        window_w: u32,
        window_h: u32,
    ) -> Result<(), String> {
        if window_w == 0 || window_h == 0 || self.swapchain == vk::SwapchainKHR::null() {
            return Ok(());
        }

        let frame_idx = self.current_frame % self.frames.len();
        unsafe {
            let in_flight = self.frames[frame_idx].in_flight;
            self.core
                .device
                .wait_for_fences(std::slice::from_ref(&in_flight), true, u64::MAX)
                .map_err(|e| format!("wait_for_fences: {e:?}"))?;

            let image_available = self.frames[frame_idx].image_available;
            let acquire = self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                image_available,
                vk::Fence::null(),
            );

            let img_index = match acquire {
                Ok((idx, _suboptimal)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.recreate(window_w, window_h)?;
                    return Ok(());
                }
                Err(e) => return Err(format!("acquire_next_image: {e:?}")),
            };

            self.core
                .device
                .reset_fences(std::slice::from_ref(&in_flight))
                .map_err(|e| format!("reset_fences: {e:?}"))?;

            let frame = &mut self.frames[frame_idx];
            frame.vbo.upload_slice(
                &self.core.instance,
                self.core.physical_device,
                &self.core.device,
                &list.vertices,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            frame.ibo.upload_slice(
                &self.core.instance,
                self.core.physical_device,
                &self.core.device,
                &list.indices,
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;

            let cmd = frame.cmd_buf;
            self.core
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e:?}"))?;
            self.core
                .device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin_command_buffer: {e:?}"))?;

            let cc = list.clear_color.unwrap_or(Color::BLACK).to_f32_array();
            let clear_val = vk::ClearValue {
                color: vk::ClearColorValue { float32: cc },
            };
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffers[img_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.extent,
                })
                .clear_values(std::slice::from_ref(&clear_val));

            self.core
                .device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);

            record_batches(
                &self.core,
                cmd,
                self.extent,
                &self.pipelines,
                Some(self.render_pass),
                frame.vbo.buffer,
                frame.ibo.buffer,
                list,
            );

            self.core.device.cmd_end_render_pass(cmd);
            self.core
                .device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {e:?}"))?;

            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let render_finished = frame.render_finished;
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&image_available))
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&cmd))
                .signal_semaphores(std::slice::from_ref(&render_finished));

            let _ql = self.core.queue_lock.lock().unwrap();
            self.core
                .device
                .queue_submit(
                    self.core.graphics_queue,
                    std::slice::from_ref(&submit),
                    in_flight,
                )
                .map_err(|e| format!("queue_submit swapchain: {e:?}"))?;

            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(std::slice::from_ref(&render_finished))
                .swapchains(std::slice::from_ref(&self.swapchain))
                .image_indices(std::slice::from_ref(&img_index));

            match self
                .swapchain_loader
                .queue_present(self.core.graphics_queue, &present_info)
            {
                Ok(false) => {}
                Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    drop(_ql);
                    self.recreate(window_w, window_h)?;
                }
                Err(e) => return Err(format!("queue_present: {e:?}")),
            }
        }

        self.current_frame = (self.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(())
    }
}

impl Drop for VkSwapchain {
    fn drop(&mut self) {
        self.destroy_swapchain_objects();
        unsafe {
            for frame in &mut self.frames {
                frame.vbo.destroy(&self.core.device);
                frame.ibo.destroy(&self.core.device);
                self.core.device.destroy_semaphore(frame.image_available, None);
                self.core.device.destroy_semaphore(frame.render_finished, None);
                self.core.device.destroy_fence(frame.in_flight, None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_loader.destroy_surface(self.surface, None);
            }
        }
    }
}

/// GPU 2D texture backed by a Vulkan `VkImage` + `VkImageView` + `VkDescriptorSet`.
pub struct Texture2D {
    pub(crate) core: Arc<VkCore>,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) descriptor_set: vk::DescriptorSet,
    pub width: i32,
    pub height: i32,
    owns_image: bool,
}

impl Texture2D {
    #[inline]
    pub fn width(&self) -> i32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> i32 {
        self.height
    }

    /// Updates the Vulkan sampler bound to this texture's descriptor set.
    pub fn set_texture_filter(
        &self,
        _thread: &crate::backend::handle::RaylibThread,
        filter: TextureFilter,
    ) {
        let sampler = match filter {
            TextureFilter::TEXTURE_FILTER_POINT => self.core.sampler_nearest,
            TextureFilter::TEXTURE_FILTER_BILINEAR => self.core.sampler_linear,
        };
        let smp_info = vk::DescriptorImageInfo::default().sampler(sampler);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&smp_info));
        unsafe {
            let _ql = self.core.queue_lock.lock().unwrap();
            let _ = self.core.device.device_wait_idle();
            self.core.device.update_descriptor_sets(&[write], &[]);
        }
    }

    /// Reads this Vulkan texture back to CPU RAM via a host-visible staging buffer.
    /// Pixels are returned top-down (Vulkan native coordinate convention).
    pub fn load_image(&self) -> Result<Image, String> {
        let w = self.width.max(1) as u32;
        let h = self.height.max(1) as u32;
        let byte_len = (w as usize) * (h as usize) * 4;
        let (staging_buf, staging_mem) = create_buffer_raw(
            &self.core.instance,
            self.core.physical_device,
            &self.core.device,
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let pool = *self.core.command_pool.lock().unwrap();
        let _ql = self.core.queue_lock.lock().unwrap();
        one_shot_commands(&self.core.device, self.core.graphics_queue, pool, |cmd| {
            transition_image_layout(
                &self.core.device,
                cmd,
                self.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                });
            unsafe {
                self.core.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging_buf,
                    &[region],
                );
            }
            transition_image_layout(
                &self.core.device,
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })?;

        let mut rgba = vec![0u8; byte_len];
        unsafe {
            let ptr = self
                .core
                .device
                .map_memory(
                    staging_mem,
                    0,
                    byte_len as vk::DeviceSize,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| format!("map staging readback: {e:?}"))? as *const u8;
            std::ptr::copy_nonoverlapping(ptr, rgba.as_mut_ptr(), byte_len);
            self.core.device.unmap_memory(staging_mem);
            self.core.device.destroy_buffer(staging_buf, None);
            self.core.device.free_memory(staging_mem, None);
        }

        Ok(Image::from_rgba(
            self.width.max(0) as u32,
            self.height.max(0) as u32,
            rgba,
        ))
    }
}

impl Drop for Texture2D {
    fn drop(&mut self) {
        unsafe {
            let _ql = self.core.queue_lock.lock().unwrap();
            let _ = self.core.device.device_wait_idle();
            let dpool = *self.core.descriptor_pool.lock().unwrap();
            let _ = self
                .core
                .device
                .free_descriptor_sets(dpool, &[self.descriptor_set]);
            if self.owns_image {
                self.core.device.destroy_image_view(self.view, None);
                self.core.device.destroy_image(self.image, None);
                self.core.device.free_memory(self.memory, None);
            }
        }
    }
}

/// Offscreen Vulkan render target (`VkFramebuffer` + `VkImage` color attachment).
pub struct RenderTexture2D {
    pub(crate) core: Arc<VkCore>,
    pub(crate) framebuffer: vk::Framebuffer,
    pub(crate) texture: Texture2D,
    pub width: u32,
    pub height: u32,
}

impl RenderTexture2D {
    #[inline]
    pub fn texture(&self) -> &Texture2D {
        &self.texture
    }
}

impl Drop for RenderTexture2D {
    fn drop(&mut self) {
        unsafe {
            let _ql = self.core.queue_lock.lock().unwrap();
            let _ = self.core.device.device_wait_idle();
            self.core.device.destroy_framebuffer(self.framebuffer, None);
            self.core.device.destroy_image_view(self.texture.view, None);
            self.core.device.destroy_image(self.texture.image, None);
            self.core.device.free_memory(self.texture.memory, None);
        }
    }
}

/// Trait implemented by float / vec2 / vec3 / vec4 uniform writes.
pub trait ShaderUniformData {
    fn as_f32_slice(&self) -> &[f32];
}

impl ShaderUniformData for f32 {
    fn as_f32_slice(&self) -> &[f32] {
        std::slice::from_ref(self)
    }
}

impl ShaderUniformData for [f32; 2] {
    fn as_f32_slice(&self) -> &[f32] {
        self
    }
}

impl ShaderUniformData for [f32; 3] {
    fn as_f32_slice(&self) -> &[f32] {
        self
    }
}

impl ShaderUniformData for [f32; 4] {
    fn as_f32_slice(&self) -> &[f32] {
        self
    }
}

/// Custom Vulkan post-process shader (SPIR-V pipeline + std140 UBO buffer).
pub struct Shader {
    pub(crate) core: Arc<VkCore>,
    vert_spirv: Vec<u32>,
    frag_spirv: Vec<u32>,
    pub(crate) rt_pipeline: vk::Pipeline,
    pub(crate) swapchain_pipeline: Mutex<Option<(vk::RenderPass, vk::Pipeline)>>,
    pub(crate) ubo_buffer: vk::Buffer,
    pub(crate) ubo_memory: vk::DeviceMemory,
    ubo_mapped: *mut u8,
    ubo_size: usize,
    pub(crate) descriptor_set: vk::DescriptorSet,
    location_by_name: HashMap<String, i32>,
    slots: Vec<UniformSlot>,
    valid: bool,
}

// SAFETY: Shader UBO writes happen strictly on the render thread.
unsafe impl Send for Shader {}
unsafe impl Sync for Shader {}

impl Shader {
    #[inline]
    pub fn is_shader_valid(&self) -> bool {
        self.valid
    }

    pub fn get_shader_location(&self, name: &str) -> i32 {
        self.location_by_name.get(name).copied().unwrap_or(-1)
    }

    pub fn set_shader_value<T: ShaderUniformData>(&mut self, loc: i32, value: T) {
        if loc < 0 {
            return;
        }
        let Some(slot) = self.slots.get(loc as usize) else {
            return;
        };
        let floats = value.as_f32_slice();
        let bytes = unsafe {
            std::slice::from_raw_parts(
                floats.as_ptr() as *const u8,
                std::mem::size_of_val(floats),
            )
        };
        let copy_len = bytes.len().min(slot.size);
        if slot.offset + copy_len <= self.ubo_size {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.ubo_mapped.add(slot.offset),
                    copy_len,
                );
            }
        }
    }

    /// Ensures a Vulkan graphics pipeline exists for `swapchain_rp` (rebuilding
    /// lazily if the swapchain was recreated with a new render pass).
    pub(crate) fn pipeline_for_pass(&self, swapchain_rp: Option<vk::RenderPass>) -> vk::Pipeline {
        let Some(rp) = swapchain_rp else {
            return self.rt_pipeline;
        };
        let mut guard = self.swapchain_pipeline.lock().unwrap();
        if let Some((cached_rp, pipe)) = *guard
            && cached_rp == rp
        {
            return pipe;
        }
        if let Some((_, old_pipe)) = guard.take() {
            unsafe {
                self.core.device.destroy_pipeline(old_pipe, None);
            }
        }
        match create_graphics_pipeline(
            &self.core.device,
            self.core.pipeline_layout,
            rp,
            &self.vert_spirv,
            &self.frag_spirv,
            BlendMode::Alpha,
        ) {
            Ok(pipe) => {
                *guard = Some((rp, pipe));
                pipe
            }
            Err(e) => {
                crate::msg::err!("vulkan custom shader pipeline rebuild failed: {e}");
                self.rt_pipeline
            }
        }
    }

    /// Binds `image_view` into `(set = 0, binding = 0)` and `sampler` into `(set = 0, binding = 1)`.
    pub(crate) fn bind_sampled_view(&self, view: vk::ImageView, sampler: vk::Sampler) {
        let img_info = vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view);
        let smp_info = vk::DescriptorImageInfo::default().sampler(sampler);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&img_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&smp_info)),
        ];
        unsafe {
            self.core.device.update_descriptor_sets(&writes, &[]);
        }
    }
}

impl Drop for Shader {
    fn drop(&mut self) {
        unsafe {
            let _ql = self.core.queue_lock.lock().unwrap();
            let _ = self.core.device.device_wait_idle();
            self.core.device.destroy_pipeline(self.rt_pipeline, None);
            if let Some((_, pipe)) = self.swapchain_pipeline.lock().unwrap().take() {
                self.core.device.destroy_pipeline(pipe, None);
            }
            let dpool = *self.core.descriptor_pool.lock().unwrap();
            let _ = self
                .core
                .device
                .free_descriptor_sets(dpool, &[self.descriptor_set]);
            self.core.device.unmap_memory(self.ubo_memory);
            self.core.device.destroy_buffer(self.ubo_buffer, None);
            self.core.device.free_memory(self.ubo_memory, None);
        }
    }
}

/// Custom shader override recorded inside a draw batch.
#[derive(Clone, Copy)]
pub struct CustomShaderBind {
    pub pipeline: vk::Pipeline,
    pub descriptor_set: vk::DescriptorSet,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ScissorRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

pub struct DrawBatch {
    pub first_index: u32,
    pub index_count: u32,
    pub descriptor_set: vk::DescriptorSet,
    pub blend_mode: BlendMode,
    pub scissor: Option<ScissorRect>,
    pub custom_pipeline: Option<vk::Pipeline>,
}

/// CPU-side 2D draw batch accumulator submitted to a Vulkan render pass.
pub struct DrawBatchList {
    pub clear_color: Option<Color>,
    pub vertices: Vec<Vertex2D>,
    pub indices: Vec<u32>,
    pub batches: Vec<DrawBatch>,
    pub active_blend: BlendMode,
    pub active_scissor: Option<ScissorRect>,
    pub active_custom_shader: Option<CustomShaderBind>,
    pub white_ds: vk::DescriptorSet,
}

impl DrawBatchList {
    pub fn new(white_ds: vk::DescriptorSet) -> Self {
        Self {
            clear_color: None,
            vertices: Vec::with_capacity(2048),
            indices: Vec::with_capacity(4096),
            batches: Vec::with_capacity(64),
            active_blend: BlendMode::Alpha,
            active_scissor: None,
            active_custom_shader: None,
            white_ds,
        }
    }

    pub fn clear(&mut self, color: Color) {
        self.clear_color = Some(color);
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
    }

    pub fn push_geometry(
        &mut self,
        descriptor_set: vk::DescriptorSet,
        verts: &[Vertex2D],
        local_indices: &[u32],
    ) {
        if verts.is_empty() || local_indices.is_empty() {
            return;
        }
        let (ds, custom_pipe) = match self.active_custom_shader {
            Some(bind) => (bind.descriptor_set, Some(bind.pipeline)),
            None => (descriptor_set, None),
        };
        let base_vertex = self.vertices.len() as u32;
        let first_index = self.indices.len() as u32;
        self.vertices.extend_from_slice(verts);
        self.indices
            .extend(local_indices.iter().map(|&i| base_vertex + i));
        let count = local_indices.len() as u32;

        if let Some(last) = self.batches.last_mut()
            && last.descriptor_set == ds
            && last.blend_mode == self.active_blend
            && last.scissor == self.active_scissor
            && last.custom_pipeline == custom_pipe
        {
            last.index_count += count;
            return;
        }
        self.batches.push(DrawBatch {
            first_index,
            index_count: count,
            descriptor_set: ds,
            blend_mode: self.active_blend,
            scissor: self.active_scissor,
            custom_pipeline: custom_pipe,
        });
    }

    pub fn push_quad(
        &mut self,
        ds: vk::DescriptorSet,
        p0: [f32; 2],
        p1: [f32; 2],
        p2: [f32; 2],
        p3: [f32; 2],
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
        uv3: [f32; 2],
        color: Color,
    ) {
        let c = color.to_f32_array();
        let verts = [
            Vertex2D { pos: p0, uv: uv0, color: c },
            Vertex2D { pos: p1, uv: uv1, color: c },
            Vertex2D { pos: p2, uv: uv2, color: c },
            Vertex2D { pos: p3, uv: uv3, color: c },
        ];
        self.push_geometry(ds, &verts, &[0, 1, 2, 0, 2, 3]);
    }

    pub fn push_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let ds = self.white_ds;
        self.push_quad(
            ds,
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            color,
        );
    }

    pub fn push_triangle(&mut self, a: Vector2, b: Vector2, c: Vector2, color: Color) {
        let col = color.to_f32_array();
        let verts = [
            Vertex2D { pos: [a.x, a.y], uv: [0.0, 0.0], color: col },
            Vertex2D { pos: [b.x, b.y], uv: [0.0, 0.0], color: col },
            Vertex2D { pos: [c.x, c.y], uv: [0.0, 0.0], color: col },
        ];
        let ds = self.white_ds;
        self.push_geometry(ds, &verts, &[0, 1, 2]);
    }

    pub fn push_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color) {
        let dx = end.x - start.x;
        let dy = end.y - start.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-4 {
            let half = (thick * 0.5).max(0.5);
            self.push_rect(start.x - half, start.y - half, half * 2.0, half * 2.0, color);
            return;
        }
        let half = (thick * 0.5).max(0.5);
        let nx = -dy / len * half;
        let ny = dx / len * half;
        let ds = self.white_ds;
        self.push_quad(
            ds,
            [start.x + nx, start.y + ny],
            [end.x + nx, end.y + ny],
            [end.x - nx, end.y - ny],
            [start.x - nx, start.y - ny],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            color,
        );
    }

    pub fn push_circle(&mut self, cx: f32, cy: f32, radius: f32, color: Color) {
        if radius <= 0.0 {
            return;
        }
        let segments = ((radius * 2.0).clamp(16.0, 72.0)) as usize;
        let col = color.to_f32_array();
        let mut verts = Vec::with_capacity(segments + 1);
        let mut inds = Vec::with_capacity(segments * 3);
        verts.push(Vertex2D {
            pos: [cx, cy],
            uv: [0.5, 0.5],
            color: col,
        });
        for i in 0..segments {
            let a = (i as f32) * std::f32::consts::TAU / (segments as f32);
            verts.push(Vertex2D {
                pos: [cx + a.cos() * radius, cy + a.sin() * radius],
                uv: [0.5, 0.5],
                color: col,
            });
            let next = if i + 1 == segments { 1 } else { (i + 2) as u32 };
            inds.push(0);
            inds.push((i + 1) as u32);
            inds.push(next);
        }
        let ds = self.white_ds;
        self.push_geometry(ds, &verts, &inds);
    }

    pub fn push_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_deg: f32,
        end_deg: f32,
        segments: i32,
        color: Color,
    ) {
        let segs = segments.max(12) as usize;
        let r0 = inner_r.max(0.0);
        let r1 = outer_r.max(r0);
        if r1 <= 0.0 {
            return;
        }
        let col = color.to_f32_array();
        let a0 = start_deg.to_radians();
        let a1 = end_deg.to_radians();
        let mut verts = Vec::with_capacity((segs + 1) * 2);
        let mut inds = Vec::with_capacity(segs * 6);
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let a = a0 + (a1 - a0) * t;
            let (sa, ca) = a.sin_cos();
            verts.push(Vertex2D {
                pos: [center.x + ca * r0, center.y + sa * r0],
                uv: [0.0, 0.0],
                color: col,
            });
            verts.push(Vertex2D {
                pos: [center.x + ca * r1, center.y + sa * r1],
                uv: [1.0, 1.0],
                color: col,
            });
        }
        for i in 0..segs {
            let b = (i * 2) as u32;
            inds.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
        }
        let ds = self.white_ds;
        self.push_geometry(ds, &verts, &inds);
    }

    pub fn push_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation_deg: f32,
        tint: Color,
    ) {
        let tw = tex.width.max(1) as f32;
        let th = tex.height.max(1) as f32;

        // Handle negative source width/height for horizontal/vertical sprite flips
        let (u0, u1) = if source.width < 0.0 {
            let u_start = source.x / tw;
            let u_end = (source.x - source.width) / tw;
            (u_end, u_start)
        } else {
            (source.x / tw, (source.x + source.width) / tw)
        };
        let (v0, v1) = if source.height < 0.0 {
            let v_start = source.y / th;
            let v_end = (source.y - source.height) / th;
            (v_end, v_start)
        } else {
            (source.y / th, (source.y + source.height) / th)
        };

        let x0 = -origin.x;
        let y0 = -origin.y;
        let x1 = dest.width - origin.x;
        let y1 = dest.height - origin.y;

        let (sin_r, cos_r) = if rotation_deg == 0.0 {
            (0.0, 1.0)
        } else {
            rotation_deg.to_radians().sin_cos()
        };

        let xform = |lx: f32, ly: f32| -> [f32; 2] {
            [
                dest.x + lx * cos_r - ly * sin_r,
                dest.y + lx * sin_r + ly * cos_r,
            ]
        };

        self.push_quad(
            tex.descriptor_set,
            xform(x0, y0),
            xform(x1, y0),
            xform(x1, y1),
            xform(x0, y1),
            [u0, v0],
            [u1, v0],
            [u1, v1],
            [u0, v1],
            tint,
        );
    }
}

unsafe fn record_batches(
    core: &VkCore,
    cmd: vk::CommandBuffer,
    extent: vk::Extent2D,
    pipelines: &PipelineSet,
    _swapchain_rp: Option<vk::RenderPass>,
    vbo: vk::Buffer,
    ibo: vk::Buffer,
    list: &DrawBatchList,
) {
    if list.batches.is_empty() {
        return;
    }

    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: extent.width as f32,
        height: extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let full_scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    let pc = PushConstants {
        inv_viewport: [
            1.0 / extent.width.max(1) as f32,
            1.0 / extent.height.max(1) as f32,
        ],
    };
    let pc_bytes = unsafe {
        std::slice::from_raw_parts(
            (&pc as *const PushConstants) as *const u8,
            std::mem::size_of::<PushConstants>(),
        )
    };

    unsafe {
        core.device.cmd_set_viewport(cmd, 0, &[viewport]);
        core.device.cmd_push_constants(
            cmd,
            core.pipeline_layout,
            vk::ShaderStageFlags::VERTEX,
            0,
            pc_bytes,
        );
        core.device.cmd_bind_vertex_buffers(cmd, 0, &[vbo], &[0]);
        core.device
            .cmd_bind_index_buffer(cmd, ibo, 0, vk::IndexType::UINT32);

        let mut bound_pipeline = vk::Pipeline::null();
        let mut bound_ds = vk::DescriptorSet::null();

        for batch in &list.batches {
            let pipe = batch
                .custom_pipeline
                .unwrap_or_else(|| pipelines.get(batch.blend_mode));
            if pipe != bound_pipeline {
                core.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                bound_pipeline = pipe;
            }
            if batch.descriptor_set != bound_ds {
                core.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    core.pipeline_layout,
                    0,
                    &[batch.descriptor_set],
                    &[],
                );
                bound_ds = batch.descriptor_set;
            }
            let sc = match batch.scissor {
                Some(r) => {
                    let x = r.x.max(0);
                    let y = r.y.max(0);
                    let w = r.w.min(extent.width.saturating_sub(x as u32));
                    let h = r.h.min(extent.height.saturating_sub(y as u32));
                    vk::Rect2D {
                        offset: vk::Offset2D { x, y },
                        extent: vk::Extent2D { width: w, height: h },
                    }
                }
                None => full_scissor,
            };
            core.device.cmd_set_scissor(cmd, 0, &[sc]);
            core.device
                .cmd_draw_indexed(cmd, batch.index_count, 1, batch.first_index, 0, 0);
        }
    }
}

// ============================================================================
// Low-level Vulkan helpers
// ============================================================================

fn find_memory_type(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
    for i in 0..mem_props.memory_type_count {
        if (type_filter & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(properties)
        {
            return Ok(i);
        }
    }
    Err("failed to find suitable Vulkan memory type".into())
}

fn create_buffer_raw(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe {
        device
            .create_buffer(&info, None)
            .map_err(|e| format!("vkCreateBuffer: {e:?}"))?
    };
    let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_type = find_memory_type(instance, phys, reqs.memory_type_bits, props)?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type);
    let memory = unsafe {
        device
            .allocate_memory(&alloc, None)
            .map_err(|e| format!("vkAllocateMemory (buffer): {e:?}"))?
    };
    unsafe {
        device
            .bind_buffer_memory(buffer, memory, 0)
            .map_err(|e| format!("vkBindBufferMemory: {e:?}"))?;
    }
    Ok((buffer, memory))
}

fn create_sampler(device: &ash::Device, filter: vk::Filter) -> Result<vk::Sampler, String> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(filter)
        .min_filter(filter)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(false)
        .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
        .unnormalized_coordinates(false)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST);
    unsafe {
        device
            .create_sampler(&info, None)
            .map_err(|e| format!("vkCreateSampler: {e:?}"))
    }
}

fn create_render_pass(
    device: &ash::Device,
    format: vk::Format,
    load_op: vk::AttachmentLoadOp,
    initial_layout: vk::ImageLayout,
    final_layout: vk::ImageLayout,
) -> Result<vk::RenderPass, String> {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(load_op)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(initial_layout)
        .final_layout(final_layout);

    let color_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);

    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(std::slice::from_ref(&color_ref));

    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        );

    let info = vk::RenderPassCreateInfo::default()
        .attachments(std::slice::from_ref(&attachment))
        .subpasses(std::slice::from_ref(&subpass))
        .dependencies(std::slice::from_ref(&dependency));

    unsafe {
        device
            .create_render_pass(&info, None)
            .map_err(|e| format!("vkCreateRenderPass: {e:?}"))
    }
}

fn create_builtin_pipelines(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    vert_spirv: &[u32],
    frag_spirv: &[u32],
) -> Result<PipelineSet, String> {
    Ok(PipelineSet {
        alpha: create_graphics_pipeline(
            device,
            layout,
            render_pass,
            vert_spirv,
            frag_spirv,
            BlendMode::Alpha,
        )?,
        rt_opaque_alpha: create_graphics_pipeline(
            device,
            layout,
            render_pass,
            vert_spirv,
            frag_spirv,
            BlendMode::RtOpaqueAlpha,
        )?,
        additive: create_graphics_pipeline(
            device,
            layout,
            render_pass,
            vert_spirv,
            frag_spirv,
            BlendMode::Additive,
        )?,
    })
}

fn create_graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    vert_spirv: &[u32],
    frag_spirv: &[u32],
    blend_mode: BlendMode,
) -> Result<vk::Pipeline, String> {
    let vert_mod = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vert_spirv), None)
            .map_err(|e| format!("create vert shader module: {e:?}"))?
    };
    let frag_mod = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(frag_spirv), None)
            .map_err(|e| {
                device.destroy_shader_module(vert_mod, None);
                format!("create frag shader module: {e:?}")
            })?
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(c"main"),
    ];

    let binding_desc = vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<Vertex2D>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);

    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(8),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding_desc))
        .vertex_attribute_descriptions(&attr_descs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE);

    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let blend_attachment = match blend_mode {
        BlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD),
        BlendMode::RtOpaqueAlpha => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD),
        BlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD),
    };

    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(std::slice::from_ref(&blend_attachment));

    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);

    let result = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&pipeline_info),
            None,
        )
    };

    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }

    match result {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(format!("vkCreateGraphicsPipelines: {e:?}")),
    }
}

fn allocate_and_write_descriptor_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    view: vk::ImageView,
    sampler: vk::Sampler,
    ubo: vk::Buffer,
    ubo_size: vk::DeviceSize,
) -> Result<vk::DescriptorSet, String> {
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&layout));
    let ds = unsafe {
        device
            .allocate_descriptor_sets(&alloc)
            .map_err(|e| format!("allocate_descriptor_sets: {e:?}"))?[0]
    };
    let img_info = vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view);
    let smp_info = vk::DescriptorImageInfo::default().sampler(sampler);
    let buf_info = vk::DescriptorBufferInfo::default()
        .buffer(ubo)
        .offset(0)
        .range(ubo_size);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&smp_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&buf_info)),
    ];
    unsafe {
        device.update_descriptor_sets(&writes, &[]);
    }
    Ok(ds)
}

fn create_image_raw(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    width: u32,
    height: u32,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let img_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .format(vk::Format::R8G8B8A8_UNORM)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(usage)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);

    let image = unsafe {
        device
            .create_image(&img_info, None)
            .map_err(|e| format!("vkCreateImage: {e:?}"))?
    };
    let reqs = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        phys,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_type);
    let memory = unsafe {
        device
            .allocate_memory(&alloc, None)
            .map_err(|e| format!("vkAllocateMemory (image): {e:?}"))?
    };
    unsafe {
        device
            .bind_image_memory(image, memory, 0)
            .map_err(|e| format!("vkBindImageMemory: {e:?}"))?;
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe {
        device
            .create_image_view(&view_info, None)
            .map_err(|e| format!("vkCreateImageView: {e:?}"))?
    };

    Ok((image, memory, view))
}

fn create_image_and_upload(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    width: u32,
    height: u32,
    rgba: &[u8],
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let (image, memory, view) = create_image_raw(instance, phys, device, width, height, usage)?;
    let byte_len = (width as usize) * (height as usize) * 4;
    let (staging_buf, staging_mem) = create_buffer_raw(
        instance,
        phys,
        device,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr = device
            .map_memory(
                staging_mem,
                0,
                byte_len as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )
            .map_err(|e| format!("map staging upload: {e:?}"))? as *mut u8;
        let copy_len = byte_len.min(rgba.len());
        std::ptr::copy_nonoverlapping(rgba.as_ptr(), ptr, copy_len);
        device.unmap_memory(staging_mem);
    }

    let res = one_shot_commands(device, queue, pool, |cmd| {
        transition_image_layout(
            device,
            cmd,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                staging_buf,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        transition_image_layout(
            device,
            cmd,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    });

    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }
    res?;
    Ok((image, memory, view))
}

fn create_render_target_image(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    width: u32,
    height: u32,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let (image, memory, view) = create_image_raw(
        instance,
        phys,
        device,
        width,
        height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    one_shot_commands(device, queue, pool, |cmd| {
        transition_image_layout(
            device,
            cmd,
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    })?;
    Ok((image, memory, view))
}

fn transition_image_layout(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) {
    let (src_access, dst_access, src_stage, dst_stage) = match (old_layout, new_layout) {
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
        ),
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::empty(),
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL) => (
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::PipelineStageFlags::TRANSFER,
        ),
        (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) => (
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::SHADER_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
        ),
        _ => (
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
        ),
    };

    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

fn one_shot_commands<F: FnOnce(vk::CommandBuffer)>(
    device: &ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    f: F,
) -> Result<(), String> {
    let alloc = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(pool)
        .command_buffer_count(1);
    let cmd = unsafe {
        device
            .allocate_command_buffers(&alloc)
            .map_err(|e| format!("allocate one_shot cmd: {e:?}"))?[0]
    };
    unsafe {
        device
            .begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin one_shot cmd: {e:?}"))?;
    }
    f(cmd);
    unsafe {
        device
            .end_command_buffer(cmd)
            .map_err(|e| format!("end one_shot cmd: {e:?}"))?;
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| format!("create one_shot fence: {e:?}"))?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        device
            .queue_submit(queue, &[submit], fence)
            .map_err(|e| format!("submit one_shot: {e:?}"))?;
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| format!("wait one_shot: {e:?}"))?;
        device.destroy_fence(fence, None);
        device.free_command_buffers(pool, &[cmd]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End-to-end headless Vulkan rendering test!
    /// Creates a real VkInstance + VkDevice (llvmpipe or hardware GPU), renders a
    /// red rectangle + blue sprite + custom GLSL->SPIR-V post-process shader into
    /// offscreen RenderTexture2Ds, reads the pixels back via Vulkan staging buffer,
    /// and asserts exact RGB values!
    #[test]
    fn vulkan_headless_render_and_custom_shader_readback() {
        let core = VkCore::new(None).expect("Vulkan VkCore::new(None) should succeed");
        let rt = core
            .create_render_texture(32, 32)
            .expect("create RenderTexture2D");

        // 1) Draw green background + red 10x10 rectangle at top-left (2, 2)
        let mut list = DrawBatchList::new(core.white_descriptor_set);
        list.clear(Color::new(0, 200, 0, 255));
        list.push_rect(2.0, 2.0, 10.0, 10.0, Color::new(255, 0, 0, 255));
        core.submit_offscreen(&rt, &list)
            .expect("submit offscreen pass");

        let readback = rt.texture().load_image().expect("GPU->CPU Vulkan readback");
        assert_eq!(readback.width, 32);
        assert_eq!(readback.height, 32);
        // Inside red rect (top-left, confirming top-down Vulkan coords!)
        let px_red = readback.get_image_data()[5 * 32 + 5];
        assert_eq!((px_red.r, px_red.g, px_red.b), (255, 0, 0));
        // Outside red rect (bottom-right)
        let px_green = readback.get_image_data()[28 * 32 + 28];
        assert_eq!((px_green.r, px_green.g, px_green.b), (0, 200, 0));

        // 2) Run a custom Raylib-style GLSL 330 post-process shader (invert + uniform tint)
        // compiled to SPIR-V via naga, blitting `rt` into `rt2`!
        let fs = r#"
#version 330
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform float u_boost;
out vec4 finalColor;
void main() {
    vec4 t = texture(texture0, fragTexCoord);
    finalColor = vec4(t.b, t.g, t.r * u_boost, 1.0);
}
"#;
        let mut shader = core
            .create_shader(None, Some(fs), None)
            .expect("compile & create custom Vulkan shader");
        assert!(shader.is_shader_valid());
        let loc = shader.get_shader_location("u_boost");
        assert!(loc >= 0);
        shader.set_shader_value(loc, 1.0f32);
        shader.bind_sampled_view(rt.texture().view, core.sampler_nearest);

        let rt2 = core
            .create_render_texture(32, 32)
            .expect("create destination RT");
        let mut list2 = DrawBatchList::new(core.white_descriptor_set);
        list2.clear(Color::BLACK);
        list2.active_custom_shader = Some(CustomShaderBind {
            pipeline: shader.pipeline_for_pass(None),
            descriptor_set: shader.descriptor_set,
        });
        list2.push_texture_pro(
            rt.texture(),
            Rectangle::new(0.0, 0.0, 32.0, 32.0),
            Rectangle::new(0.0, 0.0, 32.0, 32.0),
            Vector2::zero(),
            0.0,
            Color::WHITE,
        );
        core.submit_offscreen(&rt2, &list2)
            .expect("submit custom shader pass");

        let readback2 = rt2.texture().load_image().expect("readback post-process RT");
        // Red (255,0,0) swapped R<->B by custom shader -> Blue (0,0,255)!
        let px_swapped = readback2.get_image_data()[5 * 32 + 5];
        assert_eq!((px_swapped.r, px_swapped.g, px_swapped.b), (0, 0, 255));
    }
}
