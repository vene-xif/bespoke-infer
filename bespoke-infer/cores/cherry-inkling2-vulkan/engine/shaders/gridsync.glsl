// Grid-wide barrier for persistent kernels (megakernel): every workgroup of the dispatch must be resident (the
// dispatch launches at most as many workgroups as fit at once). Sense reversal on (count, gen): the last arriver resets
// count and bumps gen; the others spin on gen. Device-scope release on arrival (prior stores reach L2) and acquire on
// leaving (ACO invalidates the CU's vector L1 on gfx8), so plain loads after the barrier see the other workgroups'
// stores of the previous phase.
#ifndef GRIDSYNC_GLSL
#define GRIDSYNC_GLSL
#extension GL_KHR_memory_scope_semantics : require
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer GBar { uint count; uint gen; };
// Data written by other workgroups in an earlier phase must be read through these (glc: bypasses the vector L1, which
// the acquire does not invalidate on gfx8 / ACO; seen as stale reads of small arrays). Weights use the plain types.
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) coherent buffer CV4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CU32 { uint v[]; };

void grid_sync(uint64_t gbar, uint nwg) {
    barrier();
    if (gl_LocalInvocationIndex == 0u) {
        GBar b = GBar(gbar);
        uint g = atomicLoad(b.gen, gl_ScopeDevice, 0, 0);
        uint arrived = atomicAdd(b.count, 1u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
        if (arrived == nwg - 1u) {
            atomicStore(b.count, 0u, gl_ScopeDevice, 0, 0);
            atomicStore(b.gen, g + 1u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
        } else {
            while (atomicLoad(b.gen, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) == g) {
            }
        }
    }
    barrier();
    memoryBarrier(gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
}
#endif
