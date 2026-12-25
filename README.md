# mc-vk-pathtracer-core

Version-agnostic Vulkan Hardware Ray Tracing + NVIDIA SER + ReSTIR DI/GI + DLSS Ray Reconstruction guide shader core shared across all Minecraft Path Tracing eras (Classic 0.30, Indev, Alpha 1.0.16 / 1.1.2_01, Beta 1.7.3, Tekkit SMP 1.12.2, Tekkit Classic PT, and ATM10 1.21.1).

## Zero Minecraft Dependencies
- `com.mrmcclean.vkptcore.VkBase` / `VkLive` (Vulkan KHR RT + External Memory GL interop + SER)
- `ChunkMesher` / `ChunkMemory` / `MobMesher` (12-bit palette + 64x64 skin layers + 98k mob quad BLAS)
- `shaders/vk/` (`vkpath.comp`, `vkpath_ser.rgen`, `vkpath_body.glsl`)
- `shaders/compute/` (`pt_base.glsl`, `pt_light.glsl` with 16-candidate stratified RIS, `rr_restir_gi.comp`, `rr_guides.comp` for Streamline DLSS-RR)
