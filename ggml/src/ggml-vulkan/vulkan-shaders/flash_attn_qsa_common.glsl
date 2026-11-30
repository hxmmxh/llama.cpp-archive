layout(binding = 3) readonly buffer Picks { int picks[]; };
layout(binding = 4) readonly buffer Scores { float scores[]; };
layout(binding = 5) readonly buffer Blocks { int blocks[]; };
layout(binding = 6) readonly buffer Tail { int tail[]; };
layout(binding = 7) writeonly buffer Out { float dst[]; };

layout(push_constant) uniform Params {
    uint off[8];                  // bytes relative to aligned descriptor offsets
    uint qs, qh, qb, ks, kh, kb, vs, vh, vb, vd;
    uint np, nb, ratio, nq, nh, nkh, dk, dv, nk, kt, vt, splits, kd;
    float scale;
} p;

int selected_slot(uint row, uint j) {
    uint picked = p.np * p.ratio;
    if (j < picked) {
        int b = picks[p.off[3]/4 + row*p.np + j/p.ratio];
        if (uint(b) >= p.nb || (p.off[4] != 0xffffffffu && !(scores[p.off[4]/4 + row*p.nb + uint(b)] > uintBitsToFloat(0xff800000u)))) return -1;
        return blocks[p.off[5]/4 + uint(b)*p.ratio + j%p.ratio];
    }
    j -= picked;
    return j < p.ratio-1 ? tail[p.off[6]/4 + row*(p.ratio-1) + j] : -1;
}
