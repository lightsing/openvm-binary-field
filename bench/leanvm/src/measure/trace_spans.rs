//! Isolate the binary chips inside OpenVM's serial per-chip trace-generation loop.

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use eyre::{Result, eyre};
use tracing::{
    Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id},
};
use tracing_subscriber::{
    Layer, Registry,
    layer::{Context, SubscriberExt},
    registry::LookupSpan,
};

struct BinarySpan(Option<Instant>);

#[derive(Default)]
struct ChipAir(bool);

impl Visit for ChipAir {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "air" && value == "BinaryAir" {
            self.0 = true;
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "air" {
            let name = format!("{value:?}");
            self.record_str(field, name.trim_matches('"'));
        }
    }
}

#[derive(Default)]
struct TraceTimes {
    intervals: Vec<u64>,
    sync_error: Option<String>,
}

struct ChipTiming(Arc<Mutex<TraceTimes>>);

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for ChipTiming {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if attrs.metadata().name() == "single_trace_gen" {
            let mut air = ChipAir::default();
            attrs.record(&mut air);
            if air.0 {
                ctx.span(id)
                    .unwrap()
                    .extensions_mut()
                    .insert(BinarySpan(None));
            }
        }
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        let span = ctx.span(id).unwrap();
        if let Some(start) = span.extensions_mut().get_mut::<BinarySpan>() {
            // Charge preceding queued GPU work to the remaining trace stage.
            self.barrier();
            start.0 = Some(Instant::now());
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        let span = ctx.span(id).unwrap();
        if let Some(start) = span.extensions_mut().get_mut::<BinarySpan>() {
            self.barrier();
            self.0
                .lock()
                .unwrap()
                .intervals
                .push(super::ns(start.0.take().unwrap()));
        }
    }
}

impl ChipTiming {
    fn barrier(&self) {
        if let Err(error) = super::sync(crate::Device::Cuda) {
            self.0.lock().unwrap().sync_error = Some(error.to_string());
        }
    }
}

pub fn record<T>(generate: impl FnOnce() -> Result<T>) -> Result<(T, Vec<u64>)> {
    let times = Arc::new(Mutex::new(TraceTimes::default()));
    let subscriber = Registry::default().with(ChipTiming(times.clone()));
    let output = tracing::subscriber::with_default(subscriber, generate)?;
    let mut times = times.lock().unwrap();
    if let Some(error) = times.sync_error.take() {
        return Err(eyre!("{error}"));
    }
    Ok((output, std::mem::take(&mut times.intervals)))
}
