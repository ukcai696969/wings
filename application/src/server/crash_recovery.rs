//! Crash auto-recovery with backoff.
//!
//! Wings already detects crashes and restarts the server, subject to the
//! `crash_detection.timeout` guard in `server/mod.rs` (a crash that happens
//! less than `timeout` seconds after the previous one aborts the restart).
//! This module adds the policy layer on top of that:
//!
//! * how many times a crashed server is restarted (`max_attempts`),
//! * how long to wait before each attempt (`backoff_seconds`, escalating),
//! * when to give up and leave the server offline (`GiveUp`),
//! * and when a run counts as healthy again so the attempt counter resets
//!   (`healthy_seconds` of continuous uptime, or a gap of that long between
//!   crashes).
//!
//! The policy is resolved per server in
//! `server::configuration::ServerConfigurationEgg::crash_detection()` from
//! the node-wide `system.crash_detection.auto_recovery` settings and the
//! per-server (egg) overrides. It is **off by default**: with auto-recovery
//! disabled, crash handling behaves exactly as before (immediate restart
//! after the existing timeout guard). When it is enabled, the timeout guard
//! is skipped for that server and the attempt counter + backoff is the loop
//! protection instead.
//!
//! Only unexpected crashes trigger recovery. Clean stops, admin stops,
//! restarts, installs, restores and transfers never reach this code: the
//! status task in `server/mod.rs` handles those branches before the crash
//! branch, and a clean exit is only treated as a crash when
//! `detect_clean_exit_as_crash` says so.

use std::time::{Duration, Instant};

/// The resolved auto-recovery policy for one server.
///
/// Defaults are deliberately conservative: auto-recovery is off, so existing
/// servers keep today's behaviour until a host opts in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoRecoveryPolicy {
    /// Master switch for this server. The node setting is the master switch:
    /// a per-server override can disable recovery but never enable it when
    /// the node has it off.
    pub enabled: bool,
    /// Maximum number of recovery restarts per crash episode. Defaults to 3.
    pub max_attempts: u32,
    /// Delay in seconds before each attempt, 1-indexed. If a server crashes
    /// more often than there are entries, the last entry repeats.
    /// Defaults to `[10, 30, 60]`.
    pub backoff_seconds: Vec<u64>,
    /// Seconds a server must stay continuously running for the attempt
    /// counter to reset, and the gap between crashes after which a new
    /// episode starts. Defaults to 300 (5 minutes).
    pub healthy_seconds: u64,
    /// Whether the panel should be told (activity + websocket) when the
    /// attempts are exhausted and the server is left offline.
    pub alert_on_exhausted: bool,
}

impl Default for AutoRecoveryPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_attempts: 3,
            backoff_seconds: vec![10, 30, 60],
            healthy_seconds: 300,
            alert_on_exhausted: true,
        }
    }
}

impl AutoRecoveryPolicy {
    /// The effective attempt limit; a configured `0` is treated as 1 so a
    /// policy can never promise recovery while allowing no attempts.
    pub fn effective_max_attempts(&self) -> u32 {
        self.max_attempts.max(1)
    }

    /// Delay before the `attempt`-th recovery restart (1-indexed). Attempts
    /// past the end of `backoff_seconds` reuse the last entry.
    pub fn delay_for_attempt(&self, attempt: u32) -> Duration {
        let index = attempt.saturating_sub(1) as usize;
        let seconds = self
            .backoff_seconds
            .get(index)
            .or_else(|| self.backoff_seconds.last())
            .copied()
            .unwrap_or(10);
        Duration::from_secs(seconds)
    }
}

/// What to do after one recorded crash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryDecision {
    /// Restart the server after `delay`. `attempt` is 1-indexed.
    RestartAfter { attempt: u32, delay: Duration },
    /// The attempts are exhausted: leave the server offline. `attempts` is
    /// how many recovery restarts were actually tried.
    GiveUp { attempts: u32 },
}

/// Per-server auto-recovery bookkeeping, kept in memory only. A Wings
/// restart resets it, which is safe: a fresh Wings has no running server to
/// recover, and the first crash after boot starts a new episode.
#[derive(Debug, Default)]
pub struct CrashRecoveryState {
    /// Recovery restarts tried in the current episode.
    pub attempts: u32,
    /// When the current episode started.
    pub window_started_at: Option<Instant>,
    /// Whether the current episode already gave up. While set, further
    /// crashes do not restart the server until the state is reset (healthy
    /// run, or a manual start).
    pub exhausted: bool,
}

impl CrashRecoveryState {
    /// Record one crash at `now` and decide what to do. Returns `None` when
    /// the policy is disabled.
    pub fn record_crash(
        &mut self,
        policy: &AutoRecoveryPolicy,
        now: Instant,
    ) -> Option<RecoveryDecision> {
        if !policy.enabled {
            return None;
        }

        if self.exhausted {
            return Some(RecoveryDecision::GiveUp {
                attempts: self.attempts,
            });
        }

        // A crash long after the episode started is a new episode, not a
        // crash loop: reset the counter. A `healthy_seconds` of 0 disables
        // this reset, so the counter only resets after a healthy run.
        match self.window_started_at {
            Some(started)
                if policy.healthy_seconds > 0
                    && now.duration_since(started).as_secs() >= policy.healthy_seconds =>
            {
                self.attempts = 0;
                self.window_started_at = Some(now);
            }
            None => {
                self.window_started_at = Some(now);
            }
            _ => {}
        }

        self.attempts += 1;

        if self.attempts > policy.effective_max_attempts() {
            self.exhausted = true;
            Some(RecoveryDecision::GiveUp {
                attempts: policy.effective_max_attempts(),
            })
        } else {
            Some(RecoveryDecision::RestartAfter {
                attempt: self.attempts,
                delay: policy.delay_for_attempt(self.attempts),
            })
        }
    }

    /// Reset after a healthy run (or a manual start): the next crash starts
    /// a fresh episode with a full attempt budget.
    pub fn reset(&mut self) {
        self.attempts = 0;
        self.window_started_at = None;
        self.exhausted = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> AutoRecoveryPolicy {
        AutoRecoveryPolicy {
            enabled: true,
            ..AutoRecoveryPolicy::default()
        }
    }

    #[test]
    fn delay_escalates_and_repeats_last_entry() {
        let policy = policy();
        assert_eq!(policy.delay_for_attempt(1), Duration::from_secs(10));
        assert_eq!(policy.delay_for_attempt(2), Duration::from_secs(30));
        assert_eq!(policy.delay_for_attempt(3), Duration::from_secs(60));
        assert_eq!(policy.delay_for_attempt(4), Duration::from_secs(60));
        assert_eq!(policy.delay_for_attempt(100), Duration::from_secs(60));
    }

    #[test]
    fn disabled_policy_never_recovers() {
        let mut state = CrashRecoveryState::default();
        assert_eq!(
            state.record_crash(&AutoRecoveryPolicy::default(), Instant::now()),
            None
        );
        assert_eq!(state.attempts, 0);
    }

    #[test]
    fn gives_up_after_max_attempts() {
        let policy = policy();
        let mut state = CrashRecoveryState::default();
        let now = Instant::now();

        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::RestartAfter {
                attempt: 1,
                delay: Duration::from_secs(10),
            })
        );
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::RestartAfter {
                attempt: 2,
                delay: Duration::from_secs(30),
            })
        );
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::RestartAfter {
                attempt: 3,
                delay: Duration::from_secs(60),
            })
        );
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::GiveUp { attempts: 3 })
        );
        // Once exhausted, further crashes keep giving up without restarting.
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::GiveUp { attempts: 3 })
        );
    }

    #[test]
    fn long_gap_between_crashes_starts_a_new_episode() {
        let policy = policy();
        let mut state = CrashRecoveryState::default();
        let start = Instant::now();

        assert!(matches!(
            state.record_crash(&policy, start),
            Some(RecoveryDecision::RestartAfter { attempt: 1, .. })
        ));
        assert!(matches!(
            state.record_crash(&policy, start),
            Some(RecoveryDecision::RestartAfter { attempt: 2, .. })
        ));

        // 300 seconds (healthy_seconds) later: a fresh episode, attempt 1.
        let later = start + Duration::from_secs(300);
        assert_eq!(
            state.record_crash(&policy, later),
            Some(RecoveryDecision::RestartAfter {
                attempt: 1,
                delay: Duration::from_secs(10),
            })
        );
    }

    #[test]
    fn reset_restores_full_attempt_budget() {
        let policy = policy();
        let mut state = CrashRecoveryState::default();
        let now = Instant::now();

        state.record_crash(&policy, now);
        state.record_crash(&policy, now);
        state.record_crash(&policy, now);
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::GiveUp { attempts: 3 })
        );

        state.reset();
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::RestartAfter {
                attempt: 1,
                delay: Duration::from_secs(10),
            })
        );
    }

    #[test]
    fn zero_max_attempts_is_treated_as_one() {
        let policy = AutoRecoveryPolicy {
            enabled: true,
            max_attempts: 0,
            ..AutoRecoveryPolicy::default()
        };
        let mut state = CrashRecoveryState::default();
        let now = Instant::now();

        assert!(matches!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::RestartAfter { attempt: 1, .. })
        ));
        assert_eq!(
            state.record_crash(&policy, now),
            Some(RecoveryDecision::GiveUp { attempts: 1 })
        );
    }
}
