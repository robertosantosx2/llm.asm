NASM ?= nasm
LD ?= ld
BUILD := build

.PHONY: all test clean
all: test

$(BUILD):
	mkdir -p $@

$(BUILD)/moe_group.o: ../../shared/moe_group.asm | $(BUILD)
	$(NASM) -f elf64 $< -o $@

$(BUILD)/test_moe_group.o: test_moe_group.asm | $(BUILD)
	$(NASM) -f elf64 $< -o $@

$(BUILD)/test_moe_group: $(BUILD)/moe_group.o $(BUILD)/test_moe_group.o
	$(LD) -z noexecstack $^ -o $@

test: $(BUILD)/test_moe_group
	$(BUILD)/test_moe_group
	@echo "M1 CSR grouping tests: PASS"

clean:
	rm -rf $(BUILD)
