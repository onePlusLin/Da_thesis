"""Align the generated Carfield application with the pinned Carfield mailbox map."""

import sys
from pathlib import Path


def replace(path: Path, old: str, new: str, count: int = 1) -> None:
    source = path.read_text()
    if new in source:
        return
    if source.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r} in {path}")
    path.write_text(source.replace(old, new))


root = Path(sys.argv[1])
include = root / "include/carfield_lib"
host = root / "src/carfield_lib/carfield.c"

# The local RV32 sysroot provides Picolibc and compiler-rt, rather than libgloss.
replace(
    root / "CMakeLists.txt",
    'add_link_options("-L$ENV{MATCHA_SPATZ_SYSROOT}/lib")',
    'add_link_options(-nodefaultlibs "-L$ENV{MATCHA_SPATZ_SYSROOT}/lib")\nlink_libraries(-lc)',
)

# The generated DMA callers provide the tensor type through MatchTensor.
for path in (include / "spatz.h", root / "src/carfield_lib/spatz.c"):
    replace(
        path,
        "int match_transfer_type, int match_tensor_type,\n",
        "int match_transfer_type,\n",
    )
replace(
    root / "src/carfield_lib/spatz.c",
    "match_tensor_type",
    "tensor->tensor_type",
    count=3,
)
for name, count in (("spatz.c", 3), ("spatz_kernel_wrappers.c", 1)):
    replace(root / "src/carfield_lib" / name, "exit(1);", "snrt_exit(1);", count=count)

replace(
    include / "carfield.h",
    "extern const uint8_t __l2_common_start[];",
    """extern volatile uint32_t pulp_cluster_args[16];
extern volatile uint32_t spatz_args[16];

extern const uint8_t __l2_common_start[];""",
)
replace(
    host,
    "volatile uint32_t last_completed_node_id = 0xFFFFFFFF;",
    """volatile uint32_t pulp_cluster_args[16] __attribute__((section(".l2_common"), aligned(32)));
volatile uint32_t spatz_args[16] __attribute__((section(".l2_common"), aligned(32)));

volatile uint32_t last_completed_node_id = 0xFFFFFFFF;""",
)

# Carfield RTL routes the host-to-Spatz mailboxes after the two safety-to-Spatz
# mailboxes. Spatz and PULP have separate completion channels to host hart 0.
mailbox = include / "mbox.h"
replace(mailbox, "#define HOST_TO_SPATZ_C0_MBOX   0", "#define HOST_TO_SPATZ_C0_MBOX   2")
replace(mailbox, "#define HOST_TO_SPATZ_C1_MBOX   1", "#define HOST_TO_SPATZ_C1_MBOX   3")
replace(mailbox, "#define SPATZ_TO_HOST_MBOX      15", "#define SPATZ_TO_HOST_MBOX      12")
replace(mailbox, "#define HOST_MBOX_IRQ           58", "#define HOST_MBOX_IRQ           58\n#define SPATZ_HOST_MBOX_IRQ     60")

for offset, name in enumerate(("HOST_TO_SPATZ_C0_MBOX", "HOST_TO_SPATZ_C1_MBOX")):
    replace(host, f"OFFSET + {offset}*0x100);", f"OFFSET + {name}*0x100);", count=4)
replace(
    host,
    """    // Reset PLIC
    dif_rv_plic_reset(&plic0);
    
    // Set global interrupt enable in CVA6 csr""",
    """    // Set up the MMIO base before resetting the PLIC.
    mmio_region_t plic_base_addr = mmio_region_from_addr(PLIC_BASE_ADDRESS);
    dif_result_t t = dif_rv_plic_init(plic_base_addr, &plic0);
    dif_rv_plic_reset(&plic0);

    // Set global interrupt enable in CVA6 csr""",
)
replace(
    host,
    """    // Setup PLIC
    mmio_region_t plic_base_addr = mmio_region_from_addr(PLIC_BASE_ADDRESS);
    dif_result_t t = dif_rv_plic_init(plic_base_addr, &plic0);

    // Enable CLUSTER_TO_HOST_MBOX interrupt""",
    """    // Enable the host interrupts for both accelerator mailboxes.""",
)
replace(
    host,
    """    if (t != kDifOk) {
        mini_printf("Error setting PLIC IRQ %d\\r\\n", irq);
    }""",
    """    if (t != kDifOk) {
        mini_printf("Error setting PLIC IRQ %d\\r\\n", irq);
    }
    dif_rv_plic_irq_set_priority(&plic0, SPATZ_HOST_MBOX_IRQ, priority);
    dif_rv_plic_irq_set_enabled(&plic0, SPATZ_HOST_MBOX_IRQ, 0, kDifToggleEnabled);""",
)
replace(
    host,
    """        handle_interrupt_pulp_cluster_mbox();
        match_model_runtime_eoc_callback(last_completed_node_id); // TODO make it general
        dif_rv_plic_irq_complete(&plic0, 0, claim_irq);
    }""",
    """        handle_interrupt_pulp_cluster_mbox();
    } else if (claim_irq == SPATZ_HOST_MBOX_IRQ) {
        mailbox_read(SPATZ_TO_HOST_MBOX, &last_completed_node_id, &last_task_error_code);
        mailbox_clear(SPATZ_TO_HOST_MBOX);
    }
    if (claim_irq == HOST_MBOX_IRQ || claim_irq == SPATZ_HOST_MBOX_IRQ) {
        match_model_runtime_eoc_callback(last_completed_node_id);
        dif_rv_plic_irq_complete(&plic0, 0, claim_irq);
    }""",
)

main = root / "src/main.c"
source = main.read_text()
if "    load_binary();" in source:
    for device in ("pulp_cluster", "spatz"):
        source = source.replace(
            f"    // Offloading {device} runtime\n    asm volatile(\"\":::\"memory\");\n    load_binary();",
            f"""    // Load the {device} runtime into the addresses from its ELF.
    for (int i = 0; {device}_binary_sections[i].size != 0; i++) {{
        handle_host_dma_transfer({device}_binary_sections[i].src,
                                 {device}_binary_sections[i].dst,
                                 {device}_binary_sections[i].size);
    }}""",
            1,
        )
        source = source.replace(
            f"{device}_offload_async(boot_addr);",
            f"{device}_offload_async((void*){device}_boot_addr);",
            1,
        )
    if "load_binary();" in source or "_offload_async(boot_addr)" in source:
        raise ValueError(f"Unrecognized device startup template in {main}")
    main.write_text(source)
