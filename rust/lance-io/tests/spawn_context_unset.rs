// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! With no spawn-context hook registered the standard scheduler is unchanged:
//! the read runs in its spawned task without the submitter's task-locals.
//!
//! Standalone process: the hook is process-wide and set once, so this binary
//! never registers one.

use std::sync::Arc;

use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::spawn_context;
use lance_io::traits::{Reader, Writer};
use object_store::path::Path;
use tokio::io::AsyncWriteExt;

tokio::task_local! {
    static SUBMITTER: u32;
}

#[tokio::test(flavor = "multi_thread")]
async fn no_hook_leaves_the_spawned_read_unchanged() {
    let store = Arc::new(ObjectStore::memory());
    let path = Path::from("data.bin");
    let mut writer = store.create(&path).await.expect("create");
    writer.write_all(&[7u8; 1024]).await.expect("write");
    Writer::shutdown(&mut writer).await.expect("shutdown");
    let reader: Arc<dyn Reader> = Arc::from(store.open(&path).await.expect("open"));
    let config = SchedulerConfig {
        use_lite_scheduler: Some(false),
        ..SchedulerConfig::default_for_testing()
    };
    let scheduler = ScanScheduler::new(store, config);

    let (captured, data) = SUBMITTER
        .scope(7, async {
            let captured = spawn_context::capture().is_some();
            let data = scheduler
                .submit_request(reader, vec![0..100, 100..300], 0, false)
                .await
                .expect("read");
            (captured, data)
        })
        .await;
    assert!(!spawn_context::is_set());
    assert!(!captured, "no hook captures nothing");
    assert_eq!(data.iter().map(|b| b.len()).sum::<usize>(), 300);
    assert!(data.iter().flat_map(|b| b.iter()).all(|b| *b == 7));
}
