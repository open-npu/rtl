# Open-NPU RTL — Wishbone Bus Driver & Offline CSR Sync Helper (cocotb)
# SPDX-License-Identifier: Apache-2.0
#
# Lightweight Wishbone B4 single-cycle master driver for testbenches, plus
# automatic pre-START synchronization of offline precomputed geometry/scale CSRs
# from live npu_csr architectural registers.

import cocotb
from cocotb.triggers import RisingEdge

_POOL_RECIP_LUT = {
    1: 0xFFFFFFFF, 2: 0x80000000, 3: 0x55555556, 4: 0x40000000,
    5: 0x33333334, 6: 0x2AAAAAAB, 7: 0x24924925, 8: 0x20000000,
    9: 0x1C71C71D, 10: 0x1999999A, 11: 0x1745D175, 12: 0x15555556,
    13: 0x13B13B14, 14: 0x12492493, 15: 0x11111112, 16: 0x10000000,
    25: 0x0A3D70A4, 36: 0x071C71C8, 49: 0x0539782A, 64: 0x04000000,
}

OFFLINE_CSR_ADDRS = frozenset({
    0x07C, 0x080, 0x084, 0x088, 0x08C, 0x090,
    0x094, 0x098, 0x09C, 0x0A0, 0x0A4, 0x0A8, 0x0AC,
    0x0B0, 0x0B4, 0x0B8, 0x0BC, 0x0C0, 0x0C4, 0x0C8, 0x0CC,
    0x0D0, 0x0D4, 0x0D8, 0x0DC, 0x0E0, 0x0E4,
    0x0E8, 0x0EC, 0x0F0, 0x0F4, 0x0F8, 0x0FC,
    0x13C, 0x168, 0x16C, 0x170, 0x174, 0x178, 0x17C,
    0x1D4, 0x1D8, 0x1DC, 0x1E0,
})


def compute_offline_geometry(
    op_type, int16, in_h, in_w, in_c, out_h, out_w, out_c,
    kh=1, kw=1, dh=1, dw=1, sh=1, sw=1, pt=0, pl=0,
    pool_cfg=0, resize_cfg=0, tile_h=0, tile_w=0, tile_nh=1, tile_nw=1,
    in_stride_csr=0, out_stride_csr=0, explicit_tile_in_hw=0,
):
    """Compute {csr_addr: uint32_val} matching tools/tiling.py & soc/firmware/main.c."""
    eb = 2 if int16 else 1
    dh = dh if dh else 1
    dw = dw if dw else 1
    is_pool = (op_type == 3)
    is_add_cat = (op_type in (4, 7, 8))
    is_rsz = (op_type == 5)
    gpool = (pool_cfg >> 20) & 1

    if is_pool:
        ph = in_h if gpool else ((pool_cfg >> 4) & 0xF)
        pw = in_w if gpool else ((pool_cfg >> 8) & 0xF)
        psh = in_h if gpool else ((pool_cfg >> 12) & 0xF)
        psw = in_w if gpool else ((pool_cfg >> 16) & 0xF)
        kh_eff, kw_eff = ph, pw
        ntap = ph * pw
        t_sh, t_sw = psh, psw
    else:
        kh_eff = ((kh - 1) * dh + 1) if kh > 0 else 0
        kw_eff = ((kw - 1) * dw + 1) if kw > 0 else 0
        ntap = kh * kw
        t_sh, t_sw = sh, sw

    k_depth = ntap * in_c
    in_hw_elems = in_h * in_w
    in_total_words = (in_hw_elems * in_c * eb) >> 2
    in_stride_b = in_stride_csr if in_stride_csr else (in_w * in_c * eb)
    out_stride_b = out_stride_csr if out_stride_csr else (out_w * out_c * eb)

    eff_th = tile_h if tile_h > 0 else out_h
    eff_tw = tile_w if tile_h > 0 else out_w
    nh = max(1, tile_nh) if tile_h > 0 else 1
    nw = max(1, tile_nw) if tile_h > 0 else 1
    last_th = (out_h - (nh - 1) * tile_h) if tile_h > 0 else out_h
    last_tw = (out_w - (nw - 1) * tile_w) if tile_h > 0 else out_w
    if last_th <= 0 or last_th > eff_th:
        last_th = eff_th
    if last_tw <= 0 or last_tw > eff_tw:
        last_tw = eff_tw

    vol_ch = out_c if op_type in (4, 8) else (in_c if op_type == 7 else 1)
    v00 = eff_th * eff_tw * vol_ch
    v01 = eff_th * last_tw * vol_ch
    v10 = last_th * eff_tw * vol_ch
    v11 = last_th * last_tw * vol_ch

    if explicit_tile_in_hw:
        tile_in_h = (explicit_tile_in_hw >> 16) & 0xFFFF
        tile_in_w = explicit_tile_in_hw & 0xFFFF
    elif tile_h == 0:
        tile_in_h, tile_in_w = in_h, in_w
    elif is_add_cat:
        tile_in_h, tile_in_w = tile_h, tile_w
    elif is_rsz:
        rsz_sh = max(1, (resize_cfg >> 8) & 0xFF)
        rsz_sw = max(1, (resize_cfg >> 16) & 0xFF)
        if in_h > 0 and out_h > in_h * rsz_sh:
            rsz_sh = max(1, (out_h + in_h - 1) // in_h)
        if in_w > 0 and out_w > in_w * rsz_sw:
            rsz_sw = max(1, (out_w + in_w - 1) // in_w)
        rsz_mode = resize_cfg & 0xFF
        tile_in_h = ((tile_h + rsz_sh - 1) // rsz_sh) + (2 if rsz_mode else 1)
        tile_in_w = ((tile_w + rsz_sw - 1) // rsz_sw) + (2 if rsz_mode else 1)
    else:
        tile_in_h = (tile_h - 1) * t_sh + kh_eff
        tile_in_w = (tile_w - 1) * t_sw + kw_eff

    pad_left_eff = 0 if is_add_cat else pl
    pad_top_eff = 0 if is_add_cat else pt
    pad_left_w = (pad_left_eff * in_c * eb) >> 2
    load_row_w = (tile_in_w * in_c * eb) >> 2
    pad_top_sram_w = pad_top_eff * load_row_w

    if is_rsz:
        clamped_ih = min(in_h, tile_in_h)
        xfer_0 = (clamped_ih * load_row_w) & 0xFFFF
        xfer_1 = 0
    else:
        r0 = max(0, tile_in_h - pad_top_eff)
        c0 = max(0, load_row_w - pad_left_w)
        xfer_0 = (((r0 * load_row_w) & 0xFFFF) << 16) | ((r0 * c0) & 0xFFFF)
        xfer_1 = (((tile_in_h * load_row_w) & 0xFFFF) << 16) | ((tile_in_h * c0) & 0xFFFF)

    t_sh_2d = 1 if is_add_cat else t_sh
    t_sw_2d = 1 if is_add_cat else t_sw
    first_y = max(0, tile_h * t_sh_2d - pad_top_eff) * in_stride_b if tile_h > 0 else 0
    step_y = (tile_h * t_sh_2d) * in_stride_b if tile_h > 0 else 0
    first_x = max(0, tile_w * t_sw_2d - pad_left_eff) * (in_c * eb) if tile_h > 0 else 0
    step_x = (tile_w * t_sw_2d) * (in_c * eb) if tile_h > 0 else 0

    out_step_y = tile_h * out_stride_b if tile_h > 0 else 0
    out_step_x = tile_w * (out_c * eb) if tile_h > 0 else 0
    pad_out_rw = (eff_tw * out_c * eb) >> 2
    last_out_rw = (last_tw * out_c * eb) >> 2
    out_row_w = ((last_out_rw & 0xFFFF) << 16) | (pad_out_rw & 0xFFFF)
    out_xfer_0 = (((eff_th * last_out_rw) & 0xFFFF) << 16) | ((eff_th * pad_out_rw) & 0xFFFF)
    out_xfer_1 = (((last_th * last_out_rw) & 0xFFFF) << 16) | ((last_th * pad_out_rw) & 0xFFFF)

    pool_recip = 0
    if is_pool and ntap > 0:
        pool_recip = _POOL_RECIP_LUT.get(ntap, ((1 << 32) + (ntap >> 1)) // ntap) & 0xFFFFFFFF

    rsz_sc_h = rsz_sc_w = rsz_ts_h = rsz_ts_w = rsz_cs_h = rsz_cs_w = 0
    if is_rsz:
        rmode = resize_cfg & 0xFF
        rcp_oh = (((1 << 40) - 1) // out_h + 1) if out_h > 0 else 0
        rcp_ow = (((1 << 40) - 1) // out_w + 1) if out_w > 0 else 0
        if rmode == 0:
            rsz_sc_h = in_h * rcp_oh
            rsz_sc_w = in_w * rcp_ow
        else:
            rcp_hm1 = (((1 << 40) - 1) // (out_h - 1) + 1) if out_h > 1 else 0
            rcp_wm1 = (((1 << 40) - 1) // (out_w - 1) + 1) if out_w > 1 else 0
            rsz_sc_h = ((in_h - 1) << 8) * rcp_hm1 if out_h > 1 else 0
            rsz_sc_w = ((in_w - 1) << 8) * rcp_wm1 if out_w > 1 else 0
        rsz_ts_h = tile_h * rsz_sc_h
        rsz_ts_w = tile_w * rsz_sc_w
        rsz_cs_h = tile_h * in_h * rcp_oh
        rsz_cs_w = tile_w * in_w * rcp_ow

    u32 = lambda x: int(x) & 0xFFFFFFFF
    return {
        0x07C: ((kw_eff & 0xFFFF) << 16) | (kh_eff & 0xFFFF),
        0x080: ((pad_left_w & 0xFFFF) << 16) | (ntap & 0xFFFF),
        0x084: u32(k_depth),
        0x088: u32(in_hw_elems),
        0x08C: u32(in_total_words),
        0x090: ((last_tw & 0xFFFF) << 16) | (last_th & 0xFFFF),
        0x094: u32(v00),
        0x098: u32(v01),
        0x09C: u32(v10),
        0x0A0: u32(v11),
        0x0A4: ((pad_top_sram_w & 0xFFFF) << 16) | (load_row_w & 0xFFFF),
        0x0A8: u32(xfer_0),
        0x0AC: u32(xfer_1),
        0x0B0: u32(in_stride_b),
        0x0B4: u32(out_stride_b),
        0x0B8: u32(first_y),
        0x0BC: u32(step_y),
        0x0C0: u32(first_x),
        0x0C4: u32(step_x),
        0x0C8: u32(out_step_y),
        0x0CC: u32(out_step_x),
        0x0D0: u32(out_row_w),
        0x0D4: u32(out_xfer_0),
        0x0D8: u32(out_xfer_1),
        0x0E4: u32(pool_recip),
        0x0E8: u32(rsz_sc_h),
        0x0EC: u32(rsz_sc_h >> 32),
        0x0F0: u32(rsz_sc_w),
        0x0F4: u32(rsz_sc_w >> 32),
        0x0F8: u32(rsz_ts_h),
        0x0FC: u32(rsz_ts_h >> 32),
        0x13C: ((tile_in_h & 0xFFFF) << 16) | (tile_in_w & 0xFFFF),
        0x168: u32(rsz_ts_w),
        0x16C: u32(rsz_ts_w >> 32),
        0x170: u32(rsz_cs_h),
        0x174: u32(rsz_cs_h >> 32),
        0x178: u32(rsz_cs_w),
        0x17C: u32(rsz_cs_w >> 32),
    }


def _read_u32(sig, default=0):
    try:
        return int(sig.value) & 0xFFFFFFFF
    except Exception:
        return default


class OfflineCsrSync:
    """Tracks explicit CSR writes and populates offline CSRs right before CTRL_START."""

    def __init__(self, dut):
        self.dut = dut
        self.explicit = set()
        self.launched = False

    def _record_non_start_write(self, addr, data, sel):
        if addr == 0x000:
            if (sel & 0x1) and (data & 0x4):
                self.explicit.clear()
                self.launched = False
            return
        if self.launched:
            self.explicit.clear()
            self.launched = False
        if addr in OFFLINE_CSR_ADDRS:
            self.explicit.add(addr)

    async def maybe_sync_before_write(self, addr, data, sel, raw_write_fn):
        if not (addr == 0x000 and (sel & 0x1) and (data & 0x1)):
            self._record_non_start_write(addr, data, sel)
            return

        if not hasattr(self.dut, "u_csr"):
            return
        if hasattr(self.dut, "u_ctrl") and _read_u32(self.dut.u_ctrl.hw_busy, 0) != 0:
            return

        csr = self.dut.u_csr
        super_ctrl = _read_u32(csr.r_super_ctrl, 0)
        u32 = lambda x: int(x) & 0xFFFFFFFF

        if (super_ctrl & 0x1) != 0:
            in_hw = _read_u32(csr.r_super_desc0[1])
            h = (in_hw >> 16) & 0xFFFF
            w = in_hw & 0xFFFF
            in_c = _read_u32(csr.r_super_desc0[2]) & 0xFFFF
            out_c = _read_u32(csr.r_super_desc2[4]) & 0xFFFF
            tcfg = _read_u32(csr.r_super_desc0[12])
            tile_h = tcfg & 0xFFFF
            tile_w = (tcfg >> 16) & 0xFFFF
            tcnt = _read_u32(csr.r_super_desc0[13])
            tiles_h = max(1, tcnt & 0xFFFF)
            tiles_w = max(1, (tcnt >> 16) & 0xFFFF)
            eff_th = tile_h if tile_h > 0 else h
            eff_tw = tile_w if tile_w > 0 else w
            last_th = h - (tiles_h - 1) * eff_th if eff_th > 0 else h
            last_tw = w - (tiles_w - 1) * eff_tw if eff_tw > 0 else w
            if last_th <= 0 or last_th > eff_th:
                last_th = eff_th
            if last_tw <= 0 or last_tw > eff_tw:
                last_tw = eff_tw
            in_str = w * in_c
            out_str = w * out_c
            ch_w = in_c >> 2
            pad_orw = (eff_tw * out_c) >> 2
            lst_orw = (last_tw * out_c) >> 2
            vals = {
                0x088: u32(h * w),
                0x090: ((last_tw & 0xFFFF) << 16) | (last_th & 0xFFFF),
                0x094: u32(eff_th * eff_tw),
                0x098: u32(eff_th * last_tw),
                0x09C: u32(last_th * eff_tw),
                0x0A0: u32(last_th * last_tw),
                0x0B0: u32(in_str),
                0x0B4: u32(out_str),
                0x0B8: u32(max(0, eff_th - 1) * in_str),
                0x0BC: u32(eff_th * in_str),
                0x0C0: u32(max(0, eff_tw - 1) * in_c),
                0x0C4: u32(eff_tw * in_c),
                0x0C8: u32(eff_th * out_str),
                0x0CC: u32(eff_tw * out_c),
                0x0D0: ((lst_orw & 0xFFFF) << 16) | (pad_orw & 0xFFFF),
                0x0D4: (((eff_th * lst_orw) & 0xFFFF) << 16) | ((eff_th * pad_orw) & 0xFFFF),
                0x0D8: (((last_th * lst_orw) & 0xFFFF) << 16) | ((last_th * pad_orw) & 0xFFFF),
                0x1D4: (((eff_th * last_tw * ch_w) & 0xFFFF) << 16) | ((eff_th * eff_tw * ch_w) & 0xFFFF),
                0x1D8: (((last_th * last_tw * ch_w) & 0xFFFF) << 16) | ((last_th * eff_tw * ch_w) & 0xFFFF),
                0x1DC: (((last_tw * ch_w) & 0xFFFF) << 16) | ((eff_tw * ch_w) & 0xFFFF),
                0x1E0: (((last_th * ch_w) & 0xFFFF) << 16) | ((eff_th * ch_w) & 0xFFFF),
            }
        else:
            lmode = _read_u32(csr.r_layer_mode)
            pctrl = _read_u32(csr.r_post_ctrl)
            in_hw = _read_u32(csr.r_in_dim_hw)
            out_hw = _read_u32(csr.r_out_dim_hw)
            ks = _read_u32(csr.r_kernel_size)
            st = _read_u32(csr.r_stride)
            pd = _read_u32(csr.r_padding)
            tc = _read_u32(csr.r_tile_cfg)
            tcnt = _read_u32(csr.r_tile_count)
            exp_tihw = _read_u32(csr.r_tile_in_hw) if (0x13C in self.explicit) else 0
            vals = compute_offline_geometry(
                op_type=lmode & 0xF,
                int16=(pctrl >> 7) & 0x1,
                in_h=(in_hw >> 16) & 0xFFFF,
                in_w=in_hw & 0xFFFF,
                in_c=_read_u32(csr.r_in_dim_c) & 0xFFFF,
                out_h=(out_hw >> 16) & 0xFFFF,
                out_w=out_hw & 0xFFFF,
                out_c=_read_u32(csr.r_out_dim_c) & 0xFFFF,
                kh=ks & 0xFF,
                kw=(ks >> 8) & 0xFF,
                dh=(ks >> 16) & 0xFF,
                dw=(ks >> 24) & 0xFF,
                sh=st & 0xFF,
                sw=(st >> 8) & 0xFF,
                pt=pd & 0xFF,
                pl=(pd >> 8) & 0xFF,
                pool_cfg=_read_u32(csr.r_pool_cfg),
                resize_cfg=_read_u32(csr.r_resize_cfg),
                tile_h=tc & 0xFFFF,
                tile_w=(tc >> 16) & 0xFFFF,
                tile_nh=tcnt & 0xFFFF,
                tile_nw=(tcnt >> 16) & 0xFFFF,
                in_stride_csr=_read_u32(csr.r_dma_in_stride),
                out_stride_csr=_read_u32(csr.r_dma_out_stride),
                explicit_tile_in_hw=exp_tihw,
            )

        for off_addr, off_val in vals.items():
            if off_addr not in self.explicit:
                await raw_write_fn(off_addr, off_val, 0xF)
        self.launched = True


class WishboneMaster:
    """Simple Wishbone B4 single-cycle master driver."""

    def __init__(self, dut, clk, prefix="wb"):
        self.dut = dut
        self.clk = clk
        self.prefix = prefix
        self._offline_sync = OfflineCsrSync(dut)

    def _sig(self, name):
        return getattr(self.dut, f"{self.prefix}_{name}")

    async def _raw_write(self, addr, data, sel=0xF):
        self._sig("cyc_i").value = 1
        self._sig("stb_i").value = 1
        self._sig("we_i").value = 1
        self._sig("adr_i").value = addr
        self._sig("dat_i").value = data
        self._sig("sel_i").value = sel
        await RisingEdge(self.clk)
        while not self._sig("ack_o").value:
            await RisingEdge(self.clk)
        self._sig("cyc_i").value = 0
        self._sig("stb_i").value = 0
        await RisingEdge(self.clk)

    async def write(self, addr, data, sel=0xF):
        """Single-cycle Wishbone write (with offline CSR sync on top-level START)."""
        await self._offline_sync.maybe_sync_before_write(addr, data, sel, self._raw_write)
        await self._raw_write(addr, data, sel)

    async def read(self, addr):
        """Single-cycle Wishbone read. Returns data."""
        self._sig("cyc_i").value = 1
        self._sig("stb_i").value = 1
        self._sig("we_i").value = 0
        self._sig("adr_i").value = addr
        self._sig("sel_i").value = 0xF
        await RisingEdge(self.clk)
        while not self._sig("ack_o").value:
            await RisingEdge(self.clk)
        data = int(self._sig("dat_o").value)
        self._sig("cyc_i").value = 0
        self._sig("stb_i").value = 0
        await RisingEdge(self.clk)
        return data
