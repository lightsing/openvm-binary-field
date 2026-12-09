use std::sync::{Arc, Mutex};

use eyre::{OptionExt, Result, ensure};
use openvm_circuit::arch::execution_mode::Segment;
use serde::Serialize;
use tracing::{
    Event, Level, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{Layer, Registry, layer::Context, prelude::*};

const TARGET_PREFIX: &str = "openvm_circuit::arch::execution_mode::metered::";

#[derive(Serialize)]
pub struct RawEvent {
    target: String,
    level: String,
    message: String,
}

#[derive(Default)]
struct Message(Option<String>);

impl Visit for Message {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = Some(format!("{value:?}"));
        }
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<RawEvent>>>);

impl<S: Subscriber> Layer<S> for Capture {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        if meta.target().starts_with(TARGET_PREFIX)
            && matches!(*meta.level(), Level::INFO | Level::WARN)
        {
            let mut message = Message::default();
            event.record(&mut message);
            if let Some(message) = message.0 {
                self.0.lock().unwrap().push(RawEvent {
                    target: meta.target().into(),
                    level: meta.level().to_string(),
                    message,
                });
            }
        }
    }
}

pub fn capture<T>(execute: impl FnOnce() -> Result<T>) -> Result<(T, Vec<RawEvent>)> {
    let captured = Capture::default();
    let subscriber = Registry::default().with(captured.clone());
    let result = tracing::subscriber::with_default(subscriber, execute)?;
    let events = std::mem::take(&mut *captured.0.lock().unwrap());
    Ok((result, events))
}

#[derive(Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
enum Reason {
    Height { air_id: usize, air_name: String },
    Memory,
    Interactions,
}

#[derive(Serialize)]
struct Overshoot {
    raw_event_index: usize,
    probe_instret: u64,
    #[serde(flatten)]
    reason: Reason,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum SegmentEnd {
    Threshold {
        overshoot: Overshoot,
        used_safe_checkpoint: bool,
    },
    ProgramTermination,
}

#[derive(Serialize)]
struct PostInitializeProbe {
    initializing_segment: usize,
    overshoot: Overshoot,
    warning_event_index: usize,
}

#[derive(Default, Serialize)]
struct Counts {
    height: usize,
    memory: usize,
    interactions: usize,
}

impl Counts {
    fn record(&mut self, reason: &Reason) {
        match reason {
            Reason::Height { .. } => self.height += 1,
            Reason::Memory => self.memory += 1,
            Reason::Interactions => self.interactions += 1,
        }
    }
}

#[derive(Default, Serialize)]
pub struct Diagnostics {
    // Indexed by accepted segment. The final segment is created directly by on_terminate.
    segment_ends: Vec<SegmentEnd>,
    accepted_threshold_counts: Counts,
    post_initialize_overshoots: Vec<PostInitializeProbe>,
    post_initialize_overshoot_counts: Counts,
}

pub fn diagnose(raw: &[RawEvent], segments: &[Segment]) -> Result<Diagnostics> {
    let mut report = Diagnostics::default();
    let mut pending = None;
    let mut last_threshold_probe = None;
    let mut current_check_warning = false;
    for (event_index, event) in raw.iter().enumerate() {
        let message = &event.message;
        if let Some(rest) = message.strip_prefix("overshoot: instret ") {
            ensure!(
                pending.is_none(),
                "unpaired overshoot before event {event_index}"
            );
            pending = Some(parse_overshoot(rest, event_index)?);
        } else if message.starts_with("No valid checkpoint, creating segment") {
            ensure!(pending.is_some(), "checkpoint warning without overshoot");
            current_check_warning = true;
        } else if message.starts_with("Segment initialized with heights that exceed limits") {
            let overshoot = pending
                .take()
                .ok_or_eyre("post-initialize warning without overshoot")?;
            ensure!(
                !current_check_warning && last_threshold_probe == Some(overshoot.probe_instret),
                "post-initialize overshoot is unrelated to the previous segment check"
            );
            report
                .post_initialize_overshoot_counts
                .record(&overshoot.reason);
            report.post_initialize_overshoots.push(PostInitializeProbe {
                initializing_segment: report.segment_ends.len(),
                overshoot,
                warning_event_index: event_index,
            });
        } else if let Some(rest) = message.strip_prefix("Segment ") {
            let index = report.segment_ends.len();
            let segment = segments
                .get(index)
                .ok_or_eyre("extra upstream segment event")?;
            check_segment_log(rest, index, segment)?;
            let end = if message.ends_with(" [TERMINATED]") {
                ensure!(
                    pending.is_none() && index + 1 == segments.len(),
                    "unexpected termination marker"
                );
                SegmentEnd::ProgramTermination
            } else {
                let overshoot = pending
                    .take()
                    .ok_or_eyre("segment created without overshoot")?;
                let boundary = segment.instret_start + segment.num_insns;
                ensure!(
                    if current_check_warning {
                        boundary == overshoot.probe_instret
                    } else {
                        boundary < overshoot.probe_instret
                    },
                    "segment {index} boundary disagrees with checkpoint selection"
                );
                last_threshold_probe = Some(overshoot.probe_instret);
                report.accepted_threshold_counts.record(&overshoot.reason);
                SegmentEnd::Threshold {
                    overshoot,
                    used_safe_checkpoint: !std::mem::take(&mut current_check_warning),
                }
            };
            report.segment_ends.push(end);
        }
    }
    ensure!(
        pending.is_none()
            && report.segment_ends.len() == segments.len()
            && matches!(
                report.segment_ends.last(),
                Some(SegmentEnd::ProgramTermination)
            ),
        "incomplete upstream segmentation event capture"
    );
    Ok(report)
}

fn parse_overshoot(rest: &str, raw_event_index: usize) -> Result<Overshoot> {
    let mut fields = rest.split('|').map(str::trim);
    let probe_instret = fields.next().ok_or_eyre("missing probe instret")?.parse()?;
    let detail = fields.next().ok_or_eyre("missing overshoot reason")?;
    let reason = if detail.starts_with("height (") {
        let chip = fields
            .next()
            .and_then(|field| field.strip_prefix("chip "))
            .ok_or_eyre("missing height-overshoot AIR")?;
        let (id, name) = chip
            .split_once('(')
            .ok_or_eyre("missing height-overshoot AIR name")?;
        Reason::Height {
            air_id: id.trim().parse()?,
            air_name: name
                .strip_suffix(')')
                .ok_or_eyre("malformed height-overshoot AIR name")?
                .into(),
        }
    } else if detail.starts_with("total memory (") {
        Reason::Memory
    } else if detail.starts_with("total interactions (") {
        Reason::Interactions
    } else {
        return Err(eyre::eyre!("unknown overshoot reason: {detail}"));
    };
    Ok(Overshoot {
        raw_event_index,
        probe_instret,
        reason,
    })
}

fn check_segment_log(rest: &str, index: usize, segment: &Segment) -> Result<()> {
    let mut fields = rest.split('|').map(str::trim);
    let logged_index: usize = fields
        .next()
        .ok_or_eyre("missing logged segment index")?
        .parse()?;
    let start: u64 = fields
        .next()
        .and_then(|field| field.strip_prefix("instret "))
        .ok_or_eyre("missing logged segment start")?
        .trim()
        .parse()?;
    let instructions: u64 = fields
        .next()
        .and_then(|field| field.strip_suffix(" instructions"))
        .ok_or_eyre("missing logged instruction count")?
        .parse()?;
    ensure!(
        logged_index == index
            && start == segment.instret_start
            && instructions == segment.num_insns,
        "upstream log disagrees with executed segment {index}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(messages: &[&str]) -> Vec<RawEvent> {
        messages
            .iter()
            .map(|message| RawEvent {
                target: TARGET_PREFIX.into(),
                level: "test".into(),
                message: (*message).into(),
            })
            .collect()
    }

    #[test]
    fn distinguishes_checkpoint_trigger_reset_probe_and_termination() {
        let events = raw(&[
            "overshoot: instret 2000 | height (8) > max (4) | chip 17 (TestAir) ",
            "Segment 0 | instret 0 | 1000 instructions | metrics",
            "overshoot: instret 2000 | total memory (8 GB) > max (2 GB)",
            "Segment initialized with heights that exceed limits\ninstret=2000",
            "Segment 1 | instret 1000 | 1234 instructions | metrics [TERMINATED]",
        ]);
        let segments = [
            Segment::new(0, 1000, vec![]),
            Segment::new(1000, 1234, vec![]),
        ];
        let report = diagnose(&events, &segments).unwrap();
        assert_eq!(report.accepted_threshold_counts.height, 1);
        assert_eq!(report.accepted_threshold_counts.memory, 0);
        assert_eq!(report.post_initialize_overshoot_counts.memory, 1);
        assert_eq!(report.post_initialize_overshoots[0].initializing_segment, 1);
        let SegmentEnd::Threshold {
            overshoot,
            used_safe_checkpoint,
        } = &report.segment_ends[0]
        else {
            panic!("missing accepted threshold");
        };
        assert!(*used_safe_checkpoint);
        assert_eq!(overshoot.probe_instret, 2000);
        assert!(matches!(
            overshoot.reason,
            Reason::Height { air_id: 17, .. }
        ));
        assert!(matches!(
            report.segment_ends[1],
            SegmentEnd::ProgramTermination
        ));
    }

    #[test]
    fn current_check_can_create_a_segment_without_a_safe_checkpoint() {
        let events = raw(&[
            "overshoot: instret 1000 | total interactions (10) > max (1)",
            "No valid checkpoint, creating segment using instret=1000",
            "Segment 0 | instret 0 | 1000 instructions | metrics",
            "Segment 1 | instret 1000 | 100 instructions | metrics [TERMINATED]",
        ]);
        let segments = [
            Segment::new(0, 1000, vec![]),
            Segment::new(1000, 100, vec![]),
        ];
        let report = diagnose(&events, &segments).unwrap();
        assert_eq!(report.accepted_threshold_counts.interactions, 1);
        assert!(matches!(
            report.segment_ends[0],
            SegmentEnd::Threshold {
                used_safe_checkpoint: false,
                ..
            }
        ));
        assert!(diagnose(&events[1..], &segments).is_err());
    }
}
