//! Smoke tests against the real api.openf1.org. Ignored by default, because
//! CI and the cloud sessions this was built in can't reach it; run them on a
//! machine with internet access:
//!
//! ```sh
//! cargo test -p openf1 --test live_api -- --ignored --nocapture
//! ```

use openf1::{OpenF1Client, SessionStatus};

/// 2023 Italian Grand Prix race, a session that will stay in OpenF1's archive.
const MONZA_2023_RACE: u32 = 9161;

#[test]
#[ignore = "needs internet access to api.openf1.org"]
fn historical_endpoints_return_typed_rows() {
    let client = OpenF1Client::historical().strict(true);

    let sessions = client.get_sessions(2023, "Italian Grand Prix").expect("sessions");
    assert!(sessions.iter().any(|s| s.session_key == Some(MONZA_2023_RACE)), "race session listed");

    let laps = client.get_laps(MONZA_2023_RACE).expect("laps");
    assert!(laps.len() > 900, "about 20 drivers x 51 laps, got {}", laps.len());
    assert!(laps.iter().all(|lap| lap.driver_number.is_some() && lap.lap_number.is_some()));
    assert!(laps.iter().filter(|lap| lap.date_start.is_some()).count() > 900, "date_start parses");

    let stints = client.get_stints(MONZA_2023_RACE).expect("stints");
    assert!(stints.iter().all(|s| s.compound.is_some()));

    let car = client
        .get_car_data(MONZA_2023_RACE, Some(1), Some("2023-09-03T13:10:00"), Some("2023-09-03T13:11:00"))
        .expect("car_data");
    assert!(car.len() > 100, "a minute of ~3.7 Hz telemetry, got {}", car.len());
    assert!(car.iter().all(|s| s.date.is_some() && s.speed.is_some()));

    assert_eq!(client.session_status(MONZA_2023_RACE).expect("status"), SessionStatus::Exists);
    println!(
        "{} sessions, {} laps, {} stints, {} car samples",
        sessions.len(),
        laps.len(),
        stints.len(),
        car.len()
    );
}
