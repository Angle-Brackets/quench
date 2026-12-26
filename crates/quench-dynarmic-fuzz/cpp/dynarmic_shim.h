#ifndef QUENCH_DYNARMIC_SHIM_H
#define QUENCH_DYNARMIC_SHIM_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QD_HALT_RETURN = 0,
    QD_HALT_SVC = 1,
    QD_HALT_BUDGET = 2,
    QD_HALT_EXCEPTION = 3,
    QD_HALT_INTERPRETER_FALLBACK = 4,
};

typedef struct QdCallbacks {
    void* user;
    bool (*read_code)(void* user, uint32_t addr, uint32_t* out_word);
    uint8_t (*read8)(void* user, uint32_t addr);
    uint16_t (*read16)(void* user, uint32_t addr);
    uint32_t (*read32)(void* user, uint32_t addr);
    uint64_t (*read64)(void* user, uint32_t addr);
    void (*write8)(void* user, uint32_t addr, uint8_t value);
    void (*write16)(void* user, uint32_t addr, uint16_t value);
    void (*write32)(void* user, uint32_t addr, uint32_t value);
    void (*write64)(void* user, uint32_t addr, uint64_t value);
    void (*svc)(void* user, uint32_t swi);
    const uint32_t* tls_ptr;
} QdCallbacks;

typedef struct QdState {
    uint32_t r[16];
    uint32_t ext_regs[32];
    uint32_t cpsr;
    uint32_t fpscr;
    uint64_t ticks_executed;
    uint32_t halt_kind;
    uint32_t svc_imm;
    uint32_t exception_pc;
    uint32_t exception_code;
} QdState;

typedef struct QdJit QdJit;

QdJit* qd_jit_create(const QdCallbacks* cbs, uint32_t return_addr);
void qd_jit_destroy(QdJit* jit);
void qd_jit_clear_cache(QdJit* jit);
int qd_jit_run(QdJit* jit, QdState* state, uint64_t tick_budget);

#ifdef __cplusplus
}
#endif

#endif /* QUENCH_DYNARMIC_SHIM_H */
