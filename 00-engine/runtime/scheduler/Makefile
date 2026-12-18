NASM ?= nasm
LD ?= ld
BUILD := build
ASMFLAGS := -Werror -f elf64 -I./
.PHONY: all test test-kv-layout test-kv-span test-kv-pool test-kv-slots test-kv-tx test-orchestra
all: $(BUILD)/test-native $(BUILD)/test-kv-layout $(BUILD)/test-kv-span $(BUILD)/test-kv-pool $(BUILD)/test-kv-slots $(BUILD)/test-kv-tx $(BUILD)/test-orchestra $(BUILD)/libscheduler.so $(BUILD)/liborchestra.so

$(BUILD):
	mkdir -p $@

$(BUILD)/scheduler.o: scheduler.asm scheduler_abi.inc radix.inc batch.inc verify.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/kv_layout.o: kv_layout.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/kv_span.o: kv_span.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test_kv_span.o: test_kv_span.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-kv-span: $(BUILD)/kv_layout.o $(BUILD)/kv_span.o $(BUILD)/test_kv_span.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-kv-span: $(BUILD)/test-kv-span

$(BUILD)/test_kv_layout.o: test_kv_layout.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-kv-layout: $(BUILD)/kv_layout.o $(BUILD)/test_kv_layout.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-kv-layout: $(BUILD)/test-kv-layout

$(BUILD)/kv_pool.o: kv_pool.asm kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test_kv_pool.o: test_kv_pool.asm kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-kv-pool: $(BUILD)/kv_layout.o $(BUILD)/kv_pool.o $(BUILD)/test_kv_pool.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-kv-pool: $(BUILD)/test-kv-pool
	$(BUILD)/test-kv-pool
$(BUILD)/kv_slots.o: kv_slots.asm kv_slots_abi.inc kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test_kv_slots.o: test_kv_slots.asm kv_slots_abi.inc kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-kv-slots: $(BUILD)/kv_layout.o $(BUILD)/kv_pool.o $(BUILD)/kv_slots.o $(BUILD)/test_kv_slots.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-kv-slots: $(BUILD)/test-kv-slots
	$(BUILD)/test-kv-slots
$(BUILD)/kv_tx.o: kv_tx.asm kv_tx_abi.inc kv_slots_abi.inc kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test_kv_tx.o: test_kv_tx.asm kv_tx_abi.inc kv_slots_abi.inc kv_pool_abi.inc scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-kv-tx: $(BUILD)/kv_layout.o $(BUILD)/kv_span.o $(BUILD)/kv_pool.o $(BUILD)/kv_slots.o $(BUILD)/kv_tx.o $(BUILD)/test_kv_tx.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-kv-tx: $(BUILD)/test-kv-tx
	$(BUILD)/test-kv-tx

$(BUILD)/native.o: test_native.asm scheduler_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-native: $(BUILD)/native.o $(BUILD)/scheduler.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/orchestra_commit.o: orchestra_commit.asm orchestra_commit_abi.inc scheduler_abi.inc kv_tx_abi.inc kv_slots_abi.inc kv_pool_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test_orchestra_commit.o: test_orchestra_commit.asm orchestra_commit_abi.inc scheduler_abi.inc kv_tx_abi.inc kv_slots_abi.inc kv_pool_abi.inc | $(BUILD)
	$(NASM) $(ASMFLAGS) -o $@ $<

$(BUILD)/test-orchestra: $(BUILD)/scheduler.o $(BUILD)/kv_layout.o $(BUILD)/kv_span.o $(BUILD)/kv_pool.o $(BUILD)/kv_slots.o $(BUILD)/kv_tx.o $(BUILD)/orchestra_commit.o $(BUILD)/test_orchestra_commit.o
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

test-orchestra: $(BUILD)/test-orchestra
	$(BUILD)/test-orchestra

$(BUILD)/libscheduler.so: $(BUILD)/scheduler.o
	$(LD) -shared -Bsymbolic-functions -z defs -z noexecstack -o $@ $<

$(BUILD)/liborchestra.so: $(BUILD)/scheduler.o $(BUILD)/kv_layout.o $(BUILD)/kv_span.o $(BUILD)/kv_pool.o $(BUILD)/kv_slots.o $(BUILD)/kv_tx.o $(BUILD)/orchestra_commit.o
	$(LD) -shared -Bsymbolic-functions -z defs -z noexecstack -o $@ $^

test: all
	$(BUILD)/test-native
	$(BUILD)/test-kv-layout
	$(BUILD)/test-kv-span
	$(BUILD)/test-kv-pool
	$(BUILD)/test-kv-slots
	$(BUILD)/test-kv-tx
	$(BUILD)/test-orchestra
	python3 test_reference.py $(BUILD)/libscheduler.so
	python3 -c "import subprocess; files=['$(BUILD)/test-native','$(BUILD)/test-kv-pool','$(BUILD)/test-kv-slots','$(BUILD)/test-kv-tx','$(BUILD)/test-orchestra','$(BUILD)/libscheduler.so','$(BUILD)/liborchestra.so']; assert all(any('GNU_STACK' in line and ' RW ' in line for line in subprocess.check_output(['readelf','-lW', f],text=True).splitlines()) for f in files)"
