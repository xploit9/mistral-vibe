//! The launch file beside the executable: its shape, and a Windows app-server command in it.

use vibe_rs::startup::{parse_launch_file, resolve_launch, LaunchFile};

#[test]
fn reads_the_process_and_the_app_server_environments() {
    let file = parse_launch_file(
        r#"{"env": {"VIBE_INVOCATION_BIN": "vibe", "VIBE_APP_SERVER_BIN": ""},
            "app_server_env": {"__PYVENV_LAUNCHER__": "C:\\venv\\Scripts\\python.exe"}}"#,
    )
    .unwrap();
    assert_eq!(file.env["VIBE_INVOCATION_BIN"], "vibe");
    assert_eq!(file.env["VIBE_APP_SERVER_BIN"], "");
    assert_eq!(
        file.app_server_env["__PYVENV_LAUNCHER__"],
        r"C:\venv\Scripts\python.exe"
    );
}

#[test]
fn an_empty_file_object_changes_nothing() {
    assert_eq!(parse_launch_file("{}").unwrap(), LaunchFile::default());
}

#[test]
fn an_unknown_key_is_refused() {
    assert!(parse_launch_file(r#"{"app_server": {}}"#).is_err());
    assert!(parse_launch_file("not json").is_err());
}

#[test]
fn rejects_environment_entries_std_cannot_hold() {
    for text in [
        r#"{"env": {"": "x"}}"#,
        r#"{"env": {"A=B": "x"}}"#,
        r#"{"env": {"A\u0000B": "x"}}"#,
        r#"{"env": {"A": "x\u0000y"}}"#,
        r#"{"app_server_env": {"A=B": "x"}}"#,
    ] {
        assert!(parse_launch_file(text).is_err(), "{text}");
    }
}

#[test]
fn a_single_quoted_windows_command_keeps_its_backslashes() {
    let cmd = r"'C:\Python312\python.exe' -P -c 'from vibe.app_server.stdio import main; main()' --cli-plugins";
    let launch = resolve_launch(Some(cmd.into()), None, None, false, None);
    assert_eq!(launch.program, r"C:\Python312\python.exe");
    assert_eq!(
        launch.args,
        vec![
            "-P",
            "-c",
            "from vibe.app_server.stdio import main; main()",
            "--cli-plugins"
        ]
    );
}
