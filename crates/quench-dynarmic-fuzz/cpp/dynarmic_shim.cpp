#include "dynarmic_shim.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <variant>

#include <dynarmic/interface/A32/a32.h>
#include <dynarmic/interface/A32/arch_version.h>
#include <dynarmic/interface/A32/config.h>
#include <dynarmic/interface/A32/coprocessor.h>
#include <dynarmic/interface/exclusive_monitor.h>
#include <dynarmic/interface/halt_reason.h>
#include <dynarmic/interface/optimization_flags.h>

namespace {

using Dynarmic::HaltReason;
using Dynarmic::A32::CoprocReg;
using Dynarmic::A32::Coprocessor;
using Dynarmic::A32::Exception;
using Dynarmic::A32::Jit;
using Dynarmic::A32::UserCallbacks;
using Dynarmic::A32::UserConfig;
using Dynarmic::A32::VAddr;

// 0xE7FE_DEFE is:
//   - ARM:   UDF (cond=0xE, bits[27:20]=0x7F, bits[7:4]=0xF) -> UndefinedInstruction
//   - Thumb: lower 16 bits 0xDEFE = UDF #0xFE -> UndefinedInstruction
// Triggers HaltReason::UserDefined1 in ExceptionRaised without altering registers or flags.
constexpr uint32_t kReturnUdfSentinel = 0xE7FE'DEFEu;

class QuenchCp15 final : public Coprocessor {
public:
    explicit QuenchCp15(const uint32_t* tls_ptr) : tls_ptr_(tls_ptr) {}

    std::optional<Callback> CompileInternalOperation(
        bool, unsigned, CoprocReg, CoprocReg, CoprocReg, unsigned) override {
        return std::nullopt;
    }

    CallbackOrAccessOneWord CompileSendOneWord(
        bool, unsigned, CoprocReg, CoprocReg, unsigned) override {
        return std::monostate{};
    }

    CallbackOrAccessTwoWords CompileSendTwoWords(
        bool, unsigned, CoprocReg) override {
        return std::monostate{};
    }

    CallbackOrAccessOneWord CompileGetOneWord(
        bool two, unsigned opc1, CoprocReg crn, CoprocReg crm, unsigned opc2) override {
        // MRC p15, 0, Rt, c13, c0, 3 -> TPIDRURO (user read-only TLS register)
        if (!two && opc1 == 0 && crn == CoprocReg::C13 && crm == CoprocReg::C0 && opc2 == 3) {
            return Callback{
                [](void* user_arg, std::uint32_t, std::uint32_t) -> std::uint64_t {
                    const auto* ptr = static_cast<const uint32_t*>(user_arg);
                    return ptr ? static_cast<std::uint64_t>(*ptr) : 0;
                },
                const_cast<void*>(static_cast<const void*>(tls_ptr_)),
            };
        }
        return std::monostate{};
    }

    CallbackOrAccessTwoWords CompileGetTwoWords(
        bool, unsigned, CoprocReg) override {
        return std::monostate{};
    }

    std::optional<Callback> CompileLoadWords(
        bool, bool, CoprocReg, std::optional<std::uint8_t>) override {
        return std::nullopt;
    }

    std::optional<Callback> CompileStoreWords(
        bool, bool, CoprocReg, std::optional<std::uint8_t>) override {
        return std::nullopt;
    }

private:
    const uint32_t* tls_ptr_;
};

class QdUserCallbacks final : public UserCallbacks {
public:
    QdUserCallbacks(const QdCallbacks& cbs, uint32_t return_addr)
        : cbs_(cbs), return_addr_(return_addr) {}

    void AttachJit(Jit* jit) { jit_ = jit; }

    void BeginRun(uint64_t tick_budget) {
        ticks_remaining_ = tick_budget;
        ticks_executed_ = 0;
        halt_kind_ = QD_HALT_BUDGET;
        svc_imm_ = 0;
        exception_pc_ = 0;
        exception_code_ = 0;
    }

    uint64_t ticks_executed() const { return ticks_executed_; }
    uint32_t halt_kind() const { return halt_kind_; }
    uint32_t svc_imm() const { return svc_imm_; }
    uint32_t exception_pc() const { return exception_pc_; }
    uint32_t exception_code() const { return exception_code_; }

    std::optional<std::uint32_t> MemoryReadCode(VAddr vaddr) override {
        if (vaddr == return_addr_ || vaddr == (return_addr_ + 2)) {
            return kReturnUdfSentinel;
        }
        if (cbs_.read_code) {
            uint32_t word = 0;
            if (cbs_.read_code(cbs_.user, vaddr, &word)) {
                return word;
            }
        }
        return std::nullopt;
    }

    std::uint8_t MemoryRead8(VAddr vaddr) override {
        return cbs_.read8 ? cbs_.read8(cbs_.user, vaddr) : 0;
    }

    std::uint16_t MemoryRead16(VAddr vaddr) override {
        return cbs_.read16 ? cbs_.read16(cbs_.user, vaddr) : 0;
    }

    std::uint32_t MemoryRead32(VAddr vaddr) override {
        return cbs_.read32 ? cbs_.read32(cbs_.user, vaddr) : 0;
    }

    std::uint64_t MemoryRead64(VAddr vaddr) override {
        return cbs_.read64 ? cbs_.read64(cbs_.user, vaddr) : 0;
    }

    void MemoryWrite8(VAddr vaddr, std::uint8_t value) override {
        if (cbs_.write8) {
            cbs_.write8(cbs_.user, vaddr, value);
        }
    }

    void MemoryWrite16(VAddr vaddr, std::uint16_t value) override {
        if (cbs_.write16) {
            cbs_.write16(cbs_.user, vaddr, value);
        }
    }

    void MemoryWrite32(VAddr vaddr, std::uint32_t value) override {
        if (cbs_.write32) {
            cbs_.write32(cbs_.user, vaddr, value);
        }
    }

    void MemoryWrite64(VAddr vaddr, std::uint64_t value) override {
        if (cbs_.write64) {
            cbs_.write64(cbs_.user, vaddr, value);
        }
    }

    bool MemoryWriteExclusive8(VAddr vaddr, std::uint8_t value, std::uint8_t) override {
        MemoryWrite8(vaddr, value);
        return true;
    }

    bool MemoryWriteExclusive16(VAddr vaddr, std::uint16_t value, std::uint16_t) override {
        MemoryWrite16(vaddr, value);
        return true;
    }

    bool MemoryWriteExclusive32(VAddr vaddr, std::uint32_t value, std::uint32_t) override {
        MemoryWrite32(vaddr, value);
        return true;
    }

    bool MemoryWriteExclusive64(VAddr vaddr, std::uint64_t value, std::uint64_t) override {
        MemoryWrite64(vaddr, value);
        return true;
    }

    void InterpreterFallback(VAddr pc, size_t) override {
        halt_kind_ = QD_HALT_INTERPRETER_FALLBACK;
        exception_pc_ = pc;
        exception_code_ = 0;
        if (jit_) {
            jit_->HaltExecution(HaltReason::UserDefined4);
        }
    }

    void CallSVC(std::uint32_t swi) override {
        halt_kind_ = QD_HALT_SVC;
        svc_imm_ = swi;
        if (cbs_.svc) {
            cbs_.svc(cbs_.user, swi);
        }
        if (jit_) {
            jit_->HaltExecution(HaltReason::UserDefined2);
        }
    }

    void ExceptionRaised(VAddr pc, Exception exception) override {
        if ((pc == return_addr_ || pc == (return_addr_ + 2)) &&
            (exception == Exception::UndefinedInstruction ||
             exception == Exception::NoExecuteFault)) {
            halt_kind_ = QD_HALT_RETURN;
            exception_pc_ = pc;
            exception_code_ = static_cast<uint32_t>(exception);
            if (jit_) {
                jit_->HaltExecution(HaltReason::UserDefined1);
            }
            return;
        }
        halt_kind_ = QD_HALT_EXCEPTION;
        exception_pc_ = pc;
        exception_code_ = static_cast<uint32_t>(exception);
        if (jit_) {
            jit_->HaltExecution(HaltReason::UserDefined3);
        }
    }

    void AddTicks(std::uint64_t ticks) override {
        ticks_executed_ += ticks;
        if (ticks >= ticks_remaining_) {
            ticks_remaining_ = 0;
        } else {
            ticks_remaining_ -= ticks;
        }
    }

    std::uint64_t GetTicksRemaining() override {
        return ticks_remaining_;
    }

private:
    QdCallbacks cbs_;
    uint32_t return_addr_;
    Jit* jit_ = nullptr;
    uint64_t ticks_remaining_ = 0;
    uint64_t ticks_executed_ = 0;
    uint32_t halt_kind_ = QD_HALT_BUDGET;
    uint32_t svc_imm_ = 0;
    uint32_t exception_pc_ = 0;
    uint32_t exception_code_ = 0;
};

}  // namespace

struct QdJit {
    std::unique_ptr<Dynarmic::ExclusiveMonitor> global_monitor;
    std::unique_ptr<QdUserCallbacks> callbacks;
    std::unique_ptr<Jit> jit;
    bool clear_cache_pending = false;
};

extern "C" {

QdJit* qd_jit_create(const QdCallbacks* cbs, uint32_t return_addr) {
    if (!cbs) {
        return nullptr;
    }
    try {
        auto out = std::make_unique<QdJit>();
        out->global_monitor = std::make_unique<Dynarmic::ExclusiveMonitor>(1);
        out->callbacks = std::make_unique<QdUserCallbacks>(*cbs, return_addr);

        UserConfig config;
        config.callbacks = out->callbacks.get();
        config.processor_id = 0;
        config.global_monitor = out->global_monitor.get();
        config.arch_version = Dynarmic::A32::ArchVersion::v6K;
        config.always_little_endian = true;
        config.enable_cycle_counting = true;
        config.define_unpredictable_behaviour = false;
        config.unsafe_optimizations = false;
        // Disable GetSetElimination so Dynarmic does not drop dead MMIO reads before comparing traces.
        config.optimizations =
            Dynarmic::all_safe_optimizations & ~Dynarmic::OptimizationFlag::GetSetElimination;
        config.page_table = nullptr;
        config.fastmem_pointer = std::nullopt;
        config.code_cache_size = 16 * 1024 * 1024;
        config.coprocessors[15] = std::make_shared<QuenchCp15>(cbs->tls_ptr);

        out->jit = std::make_unique<Jit>(config);
        out->callbacks->AttachJit(out->jit.get());
        return out.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qd_jit_create exception: %s\n", e.what());
        return nullptr;
    } catch (...) {
        std::fprintf(stderr, "qd_jit_create unknown exception\n");
        return nullptr;
    }
}

void qd_jit_destroy(QdJit* jit) {
    delete jit;
}

void qd_jit_clear_cache(QdJit* jit) {
    if (jit) {
        jit->clear_cache_pending = true;
    }
}

int qd_jit_run(QdJit* jit, QdState* state, uint64_t tick_budget) {
    if (!jit || !jit->jit || !jit->callbacks || !state) {
        return -1;
    }
    try {
        jit->jit->Reset();
        jit->jit->ClearExclusiveState();
        if (jit->global_monitor) {
            jit->global_monitor->Clear();
        }
        if (jit->clear_cache_pending) {
            jit->jit->ClearCache();
            jit->clear_cache_pending = false;
        }

        auto& regs = jit->jit->Regs();
        std::copy(std::begin(state->r), std::end(state->r), regs.begin());
        auto& ext = jit->jit->ExtRegs();
        std::fill(ext.begin(), ext.end(), 0u);
        std::copy(std::begin(state->ext_regs), std::end(state->ext_regs), ext.begin());
        jit->jit->SetCpsr(state->cpsr);
        jit->jit->SetFpscr(state->fpscr);

        jit->callbacks->BeginRun(tick_budget);
        HaltReason hr = jit->jit->Run();

        const auto& out_regs = jit->jit->Regs();
        std::copy(out_regs.begin(), out_regs.end(), std::begin(state->r));
        const auto& out_ext = jit->jit->ExtRegs();
        std::copy_n(out_ext.begin(), 32, std::begin(state->ext_regs));
        state->cpsr = jit->jit->Cpsr();
        state->fpscr = jit->jit->Fpscr();
        state->ticks_executed = jit->callbacks->ticks_executed();
        state->svc_imm = jit->callbacks->svc_imm();
        state->exception_pc = jit->callbacks->exception_pc();
        state->exception_code = jit->callbacks->exception_code();

        if (Dynarmic::Has(hr, HaltReason::UserDefined2)) {
            state->halt_kind = QD_HALT_SVC;
        } else if (Dynarmic::Has(hr, HaltReason::UserDefined1)) {
            state->halt_kind = QD_HALT_RETURN;
        } else if (Dynarmic::Has(hr, HaltReason::UserDefined3)) {
            state->halt_kind = QD_HALT_EXCEPTION;
        } else if (Dynarmic::Has(hr, HaltReason::UserDefined4)) {
            state->halt_kind = QD_HALT_INTERPRETER_FALLBACK;
        } else {
            state->halt_kind = QD_HALT_BUDGET;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qd_jit_run exception: %s\n", e.what());
        return -2;
    } catch (...) {
        std::fprintf(stderr, "qd_jit_run unknown exception\n");
        return -2;
    }
}

}  // extern "C"
