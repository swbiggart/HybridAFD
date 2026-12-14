// SPDX-License-Identifier: Apache-2.0
//! Scheduling decisions shared by Nemotron hybrid serving and CPU regression tests.
pub fn sharedDepthRate(hybrid: bool, head: bool, wide: bool, explicit_floor: bool) ?f64 {
    if (!hybrid or !head or wide or explicit_floor) return null;
    // Roughly double the acceptance half-life. A short burst of rejections
    // can otherwise cost a stream its last draft and all future observations.
    return 0.08;
}

/// The load plan budgets one full window inside the engine and creates N-1
/// paged lanes. Keep using the pool until this request needs the last slot.
/// The caller checks ownership, the lesson mode and the forced-paging switch.
pub fn eagerWindow(host: anytype, prompt: usize, max_tokens: usize) bool {
    if (host.e.afd == null or !host.own_free or host.paged_only) return false;
    const pages = host.pages orelse return false;
    return !pages.fits(prompt, max_tokens);
}
