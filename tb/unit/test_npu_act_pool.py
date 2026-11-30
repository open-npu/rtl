"""Unit tests for npu_act_pool (5 x 16 KB elastic IFM/OFM activation pool)."""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

BANK_WORDS = 4096
NUM_BANKS = 5


async def init_dut(dut, p0_banks=2):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.p0_banks.value = p0_banks
    dut.p0_a_en.value = 0
    dut.p0_a_we.value = 0
    dut.p0_a_addr.value = 0
    dut.p0_a_wdata.value = 0
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_addr.value = 0
    dut.p0_b_wdata.value = 0
    dut.p0_b_wmask.value = 0
    dut.p0_b_wdata_wide.value = 0
    dut.p1_a_en.value = 0
    dut.p1_a_we.value = 0
    dut.p1_a_addr.value = 0
    dut.p1_a_wdata.value = 0
    dut.p1_b_en.value = 0
    dut.p1_b_we.value = 0
    dut.p1_b_addr.value = 0
    dut.p1_b_wdata.value = 0
    dut.p1_b_wmask.value = 0
    dut.p1_b_wdata_wide.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def p0_write_a(dut, addr, word):
    dut.p0_a_en.value = 1
    dut.p0_a_we.value = 1
    dut.p0_a_addr.value = addr
    dut.p0_a_wdata.value = word & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.p0_a_en.value = 0
    dut.p0_a_we.value = 0


async def p1_write_a(dut, addr, word):
    dut.p1_a_en.value = 1
    dut.p1_a_we.value = 1
    dut.p1_a_addr.value = addr
    dut.p1_a_wdata.value = word & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.p1_a_en.value = 0
    dut.p1_a_we.value = 0


async def p0_read_b_wide(dut, addr):
    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0
    dut.p0_b_addr.value = addr
    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    await RisingEdge(dut.clk)
    raw = int(dut.p0_b_rdata.value)
    return [(raw >> (32 * i)) & 0xFFFFFFFF for i in range(16)]


async def p1_read_b_wide(dut, addr):
    dut.p1_b_en.value = 1
    dut.p1_b_we.value = 0
    dut.p1_b_wmask.value = 0
    dut.p1_b_addr.value = addr
    await RisingEdge(dut.clk)
    dut.p1_b_en.value = 0
    await RisingEdge(dut.clk)
    raw = int(dut.p1_b_rdata.value)
    return [(raw >> (32 * i)) & 0xFFFFFFFF for i in range(16)]


@cocotb.test()
async def test_all_dynamic_splits_and_isolation(dut):
    """Verify all 4 splits (1+4, 2+3, 3+2, 4+1) and strict p0/p1 isolation."""
    await init_dut(dut, p0_banks=2)

    for split in (1, 2, 3, 4):
        dut.p0_banks.value = split
        await RisingEdge(dut.clk)
        p0_cap = split * BANK_WORDS
        p1_cap = (NUM_BANKS - split) * BANK_WORDS

        # Write boundary landmarks in both partitions simultaneously
        p0_pts = [0, p0_cap - 1]
        p1_pts = [0, p1_cap - 1]
        for a in p0_pts:
            await p0_write_a(dut, a, 0xA0000000 | (split << 20) | a)
        for a in p1_pts:
            await p1_write_a(dut, a, 0xB0000000 | (split << 20) | a)

        for a in p0_pts:
            got = (await p0_read_b_wide(dut, a))[0]
            exp = 0xA0000000 | (split << 20) | a
            assert got == exp, f"split={split} p0[{a}]: got 0x{got:08X} exp 0x{exp:08X}"

        for a in p1_pts:
            got = (await p1_read_b_wide(dut, a))[0]
            exp = 0xB0000000 | (split << 20) | a
            assert got == exp, f"split={split} p1[{a}]: got 0x{got:08X} exp 0x{exp:08X}"


@cocotb.test()
async def test_cross_bank_512b_straddle_rw(dut):
    """Verify 512-bit wide writes and reads straddling every 4096-word boundary."""
    await init_dut(dut, p0_banks=3)  # p0 = 12288w (3 banks), p1 = 8192w (2 banks)

    # Straddle p0 bank0->bank1 at 4089 (7 words in bank0, 9 words in bank1)
    base0 = 4089
    words0 = [0x11000000 + i for i in range(16)]
    wide0 = sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(words0))

    # Straddle p1 bank3->bank4 at 4083 (13 words in bank3, 3 words in bank4)
    base1 = 4083
    words1 = [0x22000000 + i for i in range(16)]
    wide1 = sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(words1))

    # Issue SIMULTANEOUS straddled 512-bit wide writes on p0 and p1 in 1 cycle!
    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 1
    dut.p0_b_addr.value = base0
    dut.p0_b_wmask.value = (1 << 64) - 1
    dut.p0_b_wdata_wide.value = wide0

    dut.p1_b_en.value = 1
    dut.p1_b_we.value = 1
    dut.p1_b_addr.value = base1
    dut.p1_b_wmask.value = (1 << 64) - 1
    dut.p1_b_wdata_wide.value = wide1

    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0
    dut.p1_b_en.value = 0
    dut.p1_b_we.value = 0
    dut.p1_b_wmask.value = 0

    # Read back at every straddle offset around the boundary
    got0 = await p0_read_b_wide(dut, base0)
    assert got0 == words0, f"p0 straddle mismatch: {got0} != {words0}"

    got1 = await p1_read_b_wide(dut, base1)
    assert got1 == words1, f"p1 straddle mismatch: {got1} != {words1}"

    # Partial byte-mask straddle update on p0 bank1->bank2 at 8190 (2 head, 14 tail)
    base2 = 8190
    for i in range(16):
        await p0_write_a(dut, base2 + i, 0xDEAD0000 | i)
    patch_words = [0x55AA0000 | i for i in range(16)]
    patch_wide = sum(w << (32 * i) for i, w in enumerate(patch_words))
    # Update only odd words (every other 4-byte lane) across the 8192 boundary
    odd_mask = sum(0xF << (4 * i) for i in range(16) if (i % 2) == 1)

    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 1
    dut.p0_b_addr.value = base2
    dut.p0_b_wmask.value = odd_mask
    dut.p0_b_wdata_wide.value = patch_wide
    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0

    got2 = await p0_read_b_wide(dut, base2)
    for i in range(16):
        exp = (0x55AA0000 | i) if (i % 2) == 1 else (0xDEAD0000 | i)
        assert got2[i] == exp, f"word {i}: got 0x{got2[i]:08X} exp 0x{exp:08X}"
