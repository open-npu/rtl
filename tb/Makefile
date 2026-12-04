# Open-NPU RTL — cocotb Testbench Makefile
# SPDX-License-Identifier: Apache-2.0
#
# Usage:
#   make                          — run unit test on npu_ppu (default)
#   make DUT=npu_ppu              — explicit DUT selection (auto-finds module)
#   make DUT=npu_top MODULE=e2e.test_npu_dma_e2e  — explicit module path
#   make SIM=icarus               — use Icarus Verilog (default)
#   make SIM=verilator            — use Verilator
#
# Module auto-resolution:
#   If MODULE is not set, the Makefile searches unit/, integration/, e2e/,
#   robustness/ for test_$(DUT).py and sets MODULE accordingly.

# ─── Configuration ───
DUT        ?= npu_ppu
SIM        ?= icarus
TOPLEVEL_LANG ?= verilog

# ─── Hardware parameters (override to test different configs) ───
ARRAY_SIZE ?= 8
SPAD_KB    ?= 172
DMA_BUS_WIDTH ?= 32
DMA_BUS_PROTO ?= 0
# Tests that size flattened operand buses read these back from the environment.
export ARRAY_SIZE
export SPAD_KB
export DMA_BUS_WIDTH
export DMA_BUS_PROTO
ACC_WIDTH  ?= 44     # 40: narrow-channel; 44: default (k_depth up to 4608+); 48: future-proof
DMA_PROTO_FLAG = $(if $(filter 1 axi4,$(DMA_BUS_PROTO)),-DDMA_AXI4 -DDMA_BUS_PROTO=1,-DDMA_BUS_PROTO=0)

# ─── Paths ───
RTL_DIR    = $(shell pwd)/../src
INC_DIR    = $(shell pwd)/../include

# ─── Python path ───
# Add tb/ (for utils.*), tb/golden/ (for gen_* imports), and all test dirs
export PYTHONPATH := $(shell pwd):$(shell pwd)/golden:$(shell pwd)/unit:$(shell pwd)/integration:$(shell pwd)/e2e:$(shell pwd)/robustness

# ─── Module auto-resolution ───
# Search for test_$(DUT).py in subdirectories; fall back to bare name
ifneq ($(MODULE),)
  # Explicit MODULE override — use as-is
else
  _FOUND := $(firstword $(wildcard unit/test_$(DUT).py integration/test_$(DUT).py e2e/test_$(DUT).py robustness/test_$(DUT).py))
  ifneq ($(_FOUND),)
    # Convert path like e2e/test_npu_dma_e2e.py → e2e.test_npu_dma_e2e
    MODULE = $(subst /,.,$(basename $(_FOUND)))
  else
    MODULE = test_$(DUT)
  endif
endif

# ─── Verilog sources ───
# Hierarchical modules need their dependencies included.
ifeq ($(DUT),npu_top)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_csr.v \
                  $(RTL_DIR)/npu_cmdq.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_act_pool.v \
                  $(RTL_DIR)/npu_dma.v \
                  $(RTL_DIR)/npu_wb_to_axi4.v \
                  $(RTL_DIR)/npu_ctrl.v \
                  $(RTL_DIR)/npu_compute.v \
                  $(RTL_DIR)/npu_top.v
else ifeq ($(DUT),npu_act_pool)
VERILOG_SOURCES = $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_act_pool.v
else ifeq ($(DUT),npu_compute_tb)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_compute.v \
                  $(shell pwd)/npu_compute_tb.v
else ifeq ($(DUT),npu_compute)
VERILOG_SOURCES = $(RTL_DIR)/npu_ppu.v \
                  $(RTL_DIR)/npu_ppu_bank.v \
                  $(RTL_DIR)/npu_sram.v \
                  $(RTL_DIR)/npu_sram_wide.v \
                  $(RTL_DIR)/npu_compute.v
else
VERILOG_SOURCES = $(RTL_DIR)/$(DUT).v
endif

# ─── Compile flags ───
ifeq ($(SIM),verilator)
COMPILE_ARGS = +incdir+$(INC_DIR) -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
               -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG) \
               -Wno-fatal -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-WIDTHCONCAT
ifdef DEBUG
COMPILE_ARGS += +define+DBG_ROW
endif
ifdef VCD_TRACE
COMPILE_ARGS += +define+VCD_TRACE
endif
ifdef FAST_SIM
COMPILE_ARGS += +define+SYNTHESIS
endif
else
COMPILE_ARGS = -g2012 -I$(INC_DIR) -DARRAY_SIZE=$(ARRAY_SIZE) -DSPAD_KB=$(SPAD_KB) -DACC_WIDTH=$(ACC_WIDTH) \
               -DDMA_BUS_WIDTH=$(DMA_BUS_WIDTH) $(DMA_PROTO_FLAG)
ifdef DBG_ROW
COMPILE_ARGS += -DDBG_ROW
endif
endif

# ─── cocotb config ───
TOPLEVEL   = $(DUT)

# ─── Include cocotb Makefile ───
include $(shell cocotb-config --makefiles)/Makefile.sim
