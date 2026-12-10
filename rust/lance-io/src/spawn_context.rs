// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A process-wide, set-once hook that carries a context captured on the task
//! that submits a scan read into the task that performs it.
//!
//! The standard [`crate::scheduler::ScanScheduler`] queues reads and runs
//! each one in its own `tokio::spawn`ed task, so the submitting task's
//! task-locals (a per-caller I/O attribution label, a request id, ...) do not
//! reach the object-store request. An application that needs them registers
//! a [`CaptureFn`] once with [`set_spawn_context_hook`]:
//!
//! - the scheduler calls it on the submitting task, once per request (not
//!   per read), and hands the returned [`SpawnContext`] to every read of that
//!   request;
//! - each spawned read is polled inside [`SpawnContext::enter`].
//!
//! With no hook registered the scheduler behaves exactly as before: a submit
//! costs one `OnceLock::get`, nothing is allocated, and the same future is
//! spawned. A hook that returns `None` (the caller has no context) leaves the
//! read as it is today too. The lite scheduler polls reads on the caller's
//! task, so it needs no hook.
//!
//! The scheduler's I/O loop is shared by every caller of a scheduler, so the
//! context is never taken from it, only from the submitter.

use std::future::Future;
use std::sync::{Arc, OnceLock};

/// A context captured on a submitting task, re-entered around every poll of
/// the read it submitted.
pub trait SpawnContext: Send + Sync + 'static {
    /// Run `f` (one poll of the read) with this context entered on the
    /// current thread, e.g. through `tokio::task::LocalKey::sync_scope`.
    /// Call `f` exactly once.
    fn enter(&self, f: &mut dyn FnMut());
}

/// Captures the current task's context, or `None` if it has none. Called on
/// the submitting task, once per scan request.
pub type CaptureFn = fn() -> Option<Arc<dyn SpawnContext>>;

static HOOK: OnceLock<CaptureFn> = OnceLock::new();

/// Register the process's capture hook. Set once: a second call leaves the
/// first hook in place and returns its argument as the error.
pub fn set_spawn_context_hook(capture: CaptureFn) -> Result<(), CaptureFn> {
    HOOK.set(capture)
}

/// Whether a hook is registered.
pub fn is_set() -> bool {
    HOOK.get().is_some()
}

/// The current task's context through the registered hook; `None` when no
/// hook is registered or the hook finds no context.
pub fn capture() -> Option<Arc<dyn SpawnContext>> {
    HOOK.get().and_then(|capture| capture())
}

/// `fut`, polled inside `ctx`. Adds no allocation: the future is pinned in
/// place.
pub async fn in_context<F: Future>(ctx: Arc<dyn SpawnContext>, fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    std::future::poll_fn(move |cx| {
        let mut out = None;
        ctx.enter(&mut || {
            if out.is_none() {
                out = Some(fut.as_mut().poll(cx));
            }
        });
        // A context that skipped `f` must not strand the read: no poll means
        // no waker was registered, so poll it here, outside the context.
        out.unwrap_or_else(|| fut.as_mut().poll(cx))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    tokio::task_local! {
        static VALUE: u32;
    }

    struct Value(u32);

    impl SpawnContext for Value {
        fn enter(&self, f: &mut dyn FnMut()) {
            VALUE.sync_scope(self.0, f)
        }
    }

    /// A context that forgets to call `f`.
    struct Skips;

    impl SpawnContext for Skips {
        fn enter(&self, _f: &mut dyn FnMut()) {}
    }

    #[tokio::test]
    async fn in_context_polls_the_future_inside_the_context() {
        let seen = tokio::spawn(in_context(Arc::new(Value(7)), async {
            tokio::task::yield_now().await;
            VALUE.try_with(|v| *v).ok()
        }))
        .await
        .expect("join");
        assert_eq!(seen, Some(7));
    }

    #[tokio::test]
    async fn a_context_that_skips_the_poll_does_not_strand_the_future() {
        let seen = in_context(Arc::new(Skips), async {
            tokio::task::yield_now().await;
            VALUE.try_with(|v| *v).ok()
        })
        .await;
        assert_eq!(seen, None);
    }

    #[test]
    fn poll_is_ready_through_the_context() {
        let fut = in_context(Arc::new(Value(3)), async { VALUE.try_with(|v| *v).ok() });
        let out = futures::executor::block_on(fut);
        assert_eq!(out, Some(3));
    }
}
