// Finds a speculative draft file next to a model file that holds none of its own: see draft_sidecar.h for the names
// it accepts and the checks a file must pass.
#ifndef ANT_DRAFT_SIDECAR_H
#define ANT_DRAFT_SIDECAR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// An EAGLE-3 draft (family 0x800000E3), for a target of hidden width `width` and vocabulary `vocab`.
#define ANT_DRAFT_EAGLE3 0
/// A Gemma 4 assistant draft (family 0x800000E4), for a target of hidden width `width` and vocabulary `vocab`.
#define ANT_DRAFT_ASSISTANT 1

/// Writes the path of the draft of `kind` next to the model at `model_path` to `out` (`cap` bytes) and returns 1, or
/// returns 0 when the model's folder holds none that fits.
int ant_draft_sibling(const char *model_path, int kind, uint32_t width, uint32_t vocab, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif
