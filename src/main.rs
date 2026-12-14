mod commands;
mod fetch_url;

use std::{
    env,
    fs::{self, OpenOptions},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
    process::{Output, Stdio},
    time::Duration,
};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use clap::Parser;
use console::style;
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use tokio::{io::AsyncWriteExt, process::Command};
use uuid::Uuid;

const MAX_TOOL_ROUNDS: usize = 12;

#[derive(Parser)]
#[command(name = "kyledex", version, about = "A conversational command-line assistant")]
struct Args {
    #[arg(long)]
    model: Option<String>,

    #[arg(long)]
    resume: Option<String>,

    #[arg(long)]
    list_sessions: bool,

    prompt: Vec<String>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Message {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: ToolFunction,
}

#[derive(Clone, Deserialize, Serialize)]
struct ToolFunction {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct ReadFileArguments {
    path: String,
}

#[derive(Deserialize)]
struct ApplyPatchArguments {
    patch: String,
}

#[derive(Deserialize)]
struct ExecCommandArguments {
    command: String,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SessionRecord {
    SessionStart {
        id: Uuid,
        created_at: DateTime<Utc>,
        cwd: PathBuf,
        model: String,
    },
    Message {
        timestamp: DateTime<Utc>,
        role: String,
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
    },
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
    tools: &'a [serde_json::Value],
    tool_choice: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

#[derive(Deserialize)]
struct FetchUrlArguments {
    url: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();

    let args = Args::parse();
    let kyledex_dir = dirs::home_dir()
        .context("could not determine the home directory")?
        .join(".kyledex");
    let sessions_dir = kyledex_dir.join("sessions");

    if args.list_sessions {
        return list_sessions(&sessions_dir);
    }

    let api_key =
        env::var("KYLEDEX_API_KEY").context("KYLEDEX_API_KEY is not set")?;
    let model = args
        .model
        .or_else(|| env::var("KYLEDEX_MODEL").ok())
        .context("set KYLEDEX_MODEL or pass --model")?;
    let base_url =
        env::var("KYLEDEX_BASE_URL").context("KYLEDEX_BASE_URL is not set")?;
    let cwd = env::current_dir()
        .context("could not determine the working directory")?
        .canonicalize()
        .context("could not resolve the working directory")?;
    let approved_commands =
        commands::ApprovedCommands::load(&kyledex_dir.join("config.toml"))?;

    fs::create_dir_all(&sessions_dir).context("could not create the sessions directory")?;

    let (session_id, session_path, mut messages) = if let Some(id) = args.resume {
        resume_session(&sessions_dir, &id)?
    } else {
        new_session(&sessions_dir, &cwd, &model)?
    };

    println!(
        "{} {}",
        style("session").dim(),
        style(session_id).cyan()
    );

    if args.prompt.is_empty() {
        interactive(
            &api_key,
            &base_url,
            &model,
            &cwd,
            &approved_commands,
            &session_path,
            &mut messages,
        )
        .await
    } else {
        converse(
            &api_key,
            &base_url,
            &model,
            &cwd,
            &approved_commands,
            &session_path,
            &mut messages,
            args.prompt.join(" "),
        )
        .await
    }
}

fn new_session(
    sessions_dir: &Path,
    cwd: &Path,
    model: &str,
) -> Result<(Uuid, PathBuf, Vec<Message>)> {
    let id = Uuid::new_v4();
    let path = sessions_dir.join(format!("{id}.jsonl"));
    let mut messages = Vec::new();

    append_record(
        &path,
        &SessionRecord::SessionStart {
            id,
            created_at: Utc::now(),
            cwd: cwd.to_owned(),
            model: model.to_owned(),
        },
    )?;

    if let Some(instructions) = read_agents(cwd)? {
        let message = Message {
            role: "system".to_owned(),
            content: Some(instructions),
            tool_calls: Vec::new(),
            tool_call_id: None,
        };
        append_message(&path, &message)?;
        messages.push(message);
    }

    Ok((id, path, messages))
}

fn resume_session(
    sessions_dir: &Path,
    id: &str,
) -> Result<(Uuid, PathBuf, Vec<Message>)> {
    let id = Uuid::parse_str(id).context("the session ID is not a valid UUID")?;
    let path = sessions_dir.join(format!("{id}.jsonl"));
    let contents = fs::read_to_string(&path)
        .with_context(|| format!("could not read session {id}"))?;
    let mut messages = Vec::new();

    for line in contents.lines() {
        let record: SessionRecord =
            serde_json::from_str(line).context("the session file contains invalid JSONL")?;
        if let SessionRecord::Message {
            role,
            content,
            tool_calls,
            tool_call_id,
            ..
        } = record
        {
            messages.push(Message {
                role,
                content,
                tool_calls,
                tool_call_id,
            });
        }
    }

    Ok((id, path, messages))
}

fn list_sessions(sessions_dir: &Path) -> Result<()> {
    if !sessions_dir.is_dir() {
        println!("{}", style("no sessions found").dim());
        return Ok(());
    }

    let mut paths = Vec::new();
    for entry in fs::read_dir(sessions_dir).context("could not read the sessions directory")? {
        let path = entry?.path();
        if path.extension().and_then(|extension| extension.to_str()) == Some("jsonl") {
            paths.push(path);
        }
    }
    paths.sort();

    if paths.is_empty() {
        println!("{}", style("no sessions found").dim());
        return Ok(());
    }

    for path in paths {
        let contents = fs::read_to_string(&path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let mut session_id = None;
        let mut prompts = Vec::new();

        for line in contents.lines() {
            let record: SessionRecord =
                serde_json::from_str(line).context("a session file contains invalid JSONL")?;
            match record {
                SessionRecord::SessionStart { id, .. } => session_id = Some(id),
                SessionRecord::Message {
                    role,
                    content: Some(content),
                    ..
                } if role == "user" => {
                    prompts.push(content);
                }
                _ => {}
            }
        }

        let session_id = session_id
            .with_context(|| format!("{} has no session ID", path.display()))?;
        println!("{}", style(session_id).cyan());

        if prompts.is_empty() {
            println!("  {}", style("(no prompts)").dim());
        } else {
            for prompt in prompts {
                println!("  {} {}", style("›").green(), prompt);
            }
        }
        println!();
    }

    Ok(())
}

fn read_agents(cwd: &Path) -> Result<Option<String>> {
    for name in ["AGENTS.md", "agents.md"] {
        let path = cwd.join(name);
        if path.is_file() {
            return fs::read_to_string(&path)
                .map(Some)
                .with_context(|| format!("could not read {}", path.display()));
        }
    }

    Ok(None)
}

async fn interactive(
    api_key: &str,
    base_url: &str,
    model: &str,
    workspace: &Path,
    approved_commands: &commands::ApprovedCommands,
    session_path: &Path,
    messages: &mut Vec<Message>,
) -> Result<()> {
    loop {
        print!("{} ", style("you ›").green().bold());
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            break;
        }

        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/exit" | "/quit") {
            break;
        }
        if input == "/commands" {
            print_commands();
            continue;
        }
        if input == "/find_commands" {
            print_find_commands();
            continue;
        }
        if input == "/docker_commands" {
            print_docker_commands();
            continue;
        }

        converse(
            api_key,
            base_url,
            model,
            workspace,
            approved_commands,
            session_path,
            messages,
            input.to_owned(),
        )
        .await?;
    }

    Ok(())
}

fn print_commands() {
    println!(
        "{}",
        r#"COMMAND PAGES

  /find_commands   Find files and search source code
  /docker_commands Inspect and manage Docker containers
  /commands        Show this list
  /exit, /quit     Leave KyleDex
"#
    );
}

fn print_find_commands() {
    println!(
        "{}",
        r#"FINDING CODE CHEAT SHEET

SEARCH FILE CONTENTS WITH rg

  rg 'text' .
      Search every file below the current directory.

  rg -n -i 'special event' .
      -n  Show line numbers
      -i  Ignore uppercase/lowercase differences

  rg -n -C 5 'callback|analytic' src
      -C 5  Show five lines before and after each match
      |     Means "or" inside this regular expression

  rg -l -i 'urban[-_ ]?net|urbannet' .
      -l       Print only names of matching files
      [-_ ]?  Match an optional dash, underscore, or space

  rg -n --hidden --glob '!**/.git/**' 'pattern' .
      --hidden  Include hidden files
      --glob    Include or exclude matching paths
      !         Exclude the following glob

LIST PROJECT FILES

  rg --files
      Quickly list files that ripgrep would search.

  rg --files -g '*.rs'
      List only Rust files.

  find . -type f -name '*.java'
      .        Start in the current directory
      -type f  Return files
      -name    Match file names

READ PART OF A FILE

  sed -n '1,240p' path/to/file
      Print lines 1 through 240 without changing the file.

  sed -n '240,520p' path/to/file
      Print the next section of a long file.

INSPECT GIT

  git status --short --branch
      Show the branch and a compact list of changed files.

  git -C web status --short --branch
      Run Git as though the web directory were current.

  git submodule status --recursive
      Show every nested Git submodule and its checked-out commit.

COMBINE COMMANDS

  rg -l -i 'pattern' src | sort
      |   Send the first command's output into the second command
      sort  Put the matching file names in order

  git status --short --branch && git submodule status --recursive
      &&  Run the second command only if the first succeeds

  command 2>/dev/null
      Hide error output. Use carefully: useful errors will also disappear.

QUOTING

  'single quotes'
      Keep spaces and regular-expression characters together as one argument.

  "double quotes"
      Also keep text together, but allow shell variables such as $name.

Tip: build a complicated command one piece at a time. Run the simplest
search first, inspect its output, and then add flags, paths, pipes, or filters.
"#
    );
}

fn print_docker_commands() {
    println!(
        "{}",
        r#"DOCKER COMMANDS CHEAT SHEET

LIST CONTAINERS

  docker ps
      Show running containers.

  docker ps -a
      -a  Include stopped containers.

  docker ps --filter name=urban
      --filter  Show only containers matching a condition.

  docker ps --filter name=urban \
    --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
      --format  Choose the displayed container fields.
      table     Include column headings.
      \t        Insert a tab between columns.

  docker ps --format \
    'table {{.Names}}\t{{.Label "com.docker.compose.project"}}\t{{.Label "com.docker.compose.service"}}'
      Show each container's name, Compose project, and Compose service.

COMMON FORMAT FIELDS

  {{.ID}}       Short container ID
  {{.Names}}    Container name
  {{.Image}}    Image name
  {{.Status}}   Current status
  {{.Ports}}    Published ports
  {{.Labels}}   Container labels

INSPECT DETAILS

  docker inspect container_name
      Show detailed JSON configuration and runtime information.

  docker inspect --format '{{.State.Status}}' container_name
      Print one value from the inspection data.

  docker inspect --format '{{json .State.Health}}' container_name
      Print the container's health-check information as JSON.

READ LOGS

  docker logs container_name
      Show the container's logs.

  docker logs --tail 100 container_name
      Show only the latest 100 lines.

  docker logs --since 10m container_name
      Show logs written during the last ten minutes.

  docker logs -f container_name
      -f  Follow new log output. Press Ctrl-C to stop following.

DOCKER COMPOSE

  docker compose ps
      Show containers belonging to the current Compose project.

  docker compose logs --tail 100 service_name
      Show the latest logs for one Compose service.

  docker compose logs -f service_name
      Follow new logs for one Compose service.

OPEN A SHELL

  docker exec -it container_name sh
      Open an interactive shell inside a running container.

  docker compose exec service_name sh
      Open a shell in a running Compose service container.

  -i  Keep standard input open
  -t  Allocate an interactive terminal

IMAGES AND BUILDS

  docker images
      List locally available images.

  docker build -t image_name:tag .
      Build an image from the current directory.
      -t  Assign the image a name and tag.

COMMANDS THAT CHANGE STATE

  docker compose up -d
      Create and start the project's services in the background.

  docker compose restart service_name
      Restart one Compose service.

  docker compose stop
      Stop the project's containers without removing them.

  docker compose down
      Stop and remove the project's containers and network.

Be especially careful with docker compose down, docker rm, docker rmi,
and commands using --force or volume-removal flags. Inspect names and the
current Compose project before running commands that remove resources.
"#
    );
}

async fn converse(
    api_key: &str,
    base_url: &str,
    model: &str,
    workspace: &Path,
    approved_commands: &commands::ApprovedCommands,
    session_path: &Path,
    messages: &mut Vec<Message>,
    input: String,
) -> Result<()> {
    let user_message = Message {
        role: "user".to_owned(),
        content: Some(input),
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    append_message(session_path, &user_message)?;
    messages.push(user_message);

    let tools = [
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a UTF-8 text file inside the current workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the workspace root."
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "apply_patch",
                "description": "Check and propose a unified Git patch. The user must approve it before it is applied. Every line inside a hunk must begin with a space for unchanged context, + for an addition, or - for a removal. Example: --- a/README.md\n+++ b/README.md\n@@ -1 +1,2 @@\n # Title\n+New line\n",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "patch": {
                            "type": "string",
                            "description": "A unified patch accepted by git apply."
                        }
                    },
                    "required": ["patch"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "exec_command",
                "description": "Propose an approved read-only command or pipeline. Commands are parsed, validated, explained, and require user approval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The exact command to run with zsh -lc."
                        }
                    },
                    "required": ["command"],
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "git_diff",
                "description": "Read Git status, unstaged changes, and staged changes without modifying Git.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "fetch_url",
                "description": "Fetch a public HTTP or HTTPS URL and return readable text. Use sparingly and prefer authoritative sources.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Public HTTP or HTTPS URL to fetch."
                        }
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }
            }
        })
    ];

    let mut failed_tool_calls = std::collections::HashSet::new();

    for tool_round in 0..=MAX_TOOL_ROUNDS {
        let spinner = ProgressBar::new_spinner();
        spinner.set_style(ProgressStyle::with_template("{spinner:.cyan} thinking")?);
        spinner.enable_steady_tick(Duration::from_millis(80));

        let result = request_completion(api_key, base_url, model, messages, &tools).await;
        spinner.finish_and_clear();
        let assistant_message = result?;
        let content = assistant_message.content.clone();
        let tool_calls = assistant_message.tool_calls.clone();

        if tool_round == 8 && !tool_calls.is_empty() {
            bail!("the model exceeded the maximum number of tool-call rounds");
        }

        append_message(session_path, &assistant_message)?;
        messages.push(assistant_message);

        if tool_calls.is_empty() {
            let content = content.context("Forerunner returned no message content")?;
            println!("{}\n{}\n", style("kyledex ›").cyan().bold(), content);
            return Ok(());
        }

        let mut repeated_failed_call = false;
        for tool_call in tool_calls {
            println!(
                "{} {}",
                style("tool").dim(),
                style(&tool_call.function.name).cyan()
            );

            let tool_signature = (
                tool_call.function.name.clone(),
                tool_call.function.arguments.clone(),
            );
            let repeated_failure = failed_tool_calls.contains(&tool_signature);
            let result = if repeated_failure {
                Err(anyhow::anyhow!(
                    "this exact tool call already failed; do not retry it unchanged"
                ))
            } else {
                match tool_call.function.name.as_str() {
                "read_file" => {
                    serde_json::from_str::<ReadFileArguments>(&tool_call.function.arguments)
                        .context("read_file received invalid arguments")
                        .and_then(|arguments| {
                            read_workspace_file(workspace, &arguments.path)
                        })
                }
                "apply_patch" => {
                    match serde_json::from_str::<ApplyPatchArguments>(
                        &tool_call.function.arguments,
                    )
                    .context("apply_patch received invalid arguments")
                    {
                        Ok(arguments) => {
                            apply_workspace_patch(workspace, &arguments.patch).await
                        }
                        Err(error) => Err(error),
                    }
                }
                "exec_command" => {
                    match serde_json::from_str::<ExecCommandArguments>(
                        &tool_call.function.arguments,
                    )
                    .context("exec_command received invalid arguments")
                    {
                        Ok(arguments) => {
                            commands::execute(
                                workspace,
                                approved_commands,
                                &arguments.command,
                            )
                            .await
                        }
                        Err(error) => Err(error),
                    }
                }
                "git_diff" => read_git_diff(workspace).await,
                name => Err(anyhow::anyhow!("unsupported tool: {name}")),
                }
                "fetch_url" => {
                    let arguments: FetchUrlArguments =
                        serde_json::from_str(&tool_call.function.arguments)
                            .context("invalid arguments for fetch_url")?;
                    fetch_url::fetch_url(&arguments.url)
                }
            };

            let failed = result.is_err();
            let tool_message = Message {
                role: "tool".to_owned(),
                content: Some(match result {
                    Ok(content) => content,
                    Err(error) => format!("Error: {error:#}"),
                }),
                tool_calls: Vec::new(),
                tool_call_id: Some(tool_call.id),
            };
            append_message(session_path, &tool_message)?;
            messages.push(tool_message);

            if failed {
                failed_tool_calls.insert(tool_signature);
            }
            if repeated_failure {
                repeated_failed_call = true;
            }
        }

        if repeated_failed_call {
            bail!("the model repeated a failed tool call");
        }
    }

    unreachable!()
}

async fn request_completion(
    api_key: &str,
    base_url: &str,
    model: &str,
    messages: &[Message],
    tools: &[serde_json::Value],
) -> Result<Message> {
    for attempt in 0..2 {
        let result = async {
            let response = reqwest::Client::new()
                .post(format!("{}/chat/completions", base_url.trim_end_matches('/')))
                .bearer_auth(api_key)
                .json(&ChatRequest {
                    model,
                    messages,
                    stream: false,
                    tools,
                    tool_choice: "auto",
                })
                .send()
                .await
                .context("could not reach Forerunner")?;

            let status = response.status();
            let body = response.text().await.context("could not read the response")?;
            if !status.is_success() {
                bail!("Forerunner returned {status}: {body}");
            }

            let response: ChatResponse = serde_json::from_str(&body)
                .context("Forerunner returned an unexpected response")?;
            response
                .choices
                .into_iter()
                .next()
                .map(|choice| choice.message)
                .context("Forerunner returned no completion choices")
        }
        .await;

        match result {
            Ok(message) => return Ok(message),
            Err(error) if attempt == 1 => return Err(error),
            Err(_) => tokio::time::sleep(Duration::from_secs(1)).await,
        }
    }

    unreachable!()
}

fn read_workspace_file(workspace: &Path, path: &str) -> Result<String> {
    let requested_path = Path::new(path);
    if requested_path.is_absolute() {
        bail!("absolute paths are not allowed");
    }

    let resolved_path = workspace
        .join(requested_path)
        .canonicalize()
        .with_context(|| format!("could not resolve {path}"))?;
    if !resolved_path.starts_with(workspace) {
        bail!("path is outside the workspace");
    }
    if !resolved_path.is_file() {
        bail!("path is not a file");
    }

    let metadata = fs::metadata(&resolved_path)
        .with_context(|| format!("could not inspect {}", resolved_path.display()))?;
    if metadata.len() > 256 * 1024 {
        bail!("file is larger than 256 KiB");
    }

    fs::read_to_string(&resolved_path)
        .with_context(|| format!("could not read {}", resolved_path.display()))
}

async fn apply_workspace_patch(workspace: &Path, patch: &str) -> Result<String> {
    validate_tool_input(patch, "patch", 1024 * 1024)?;
    let patch = if patch.ends_with('\n') {
        patch.to_owned()
    } else {
        format!("{patch}\n")
    };
    ensure_git_root(workspace).await?;
    run_git_apply(workspace, &patch, true).await?;

    println!("{}\n{}\n", style("proposed patch").yellow().bold(), patch);
    if !confirm("Apply patch?")? {
        return Ok("Patch denied by user.".to_owned());
    }

    run_git_apply(workspace, &patch, false).await?;
    Ok("Patch applied successfully.".to_owned())
}

async fn read_git_diff(workspace: &Path) -> Result<String> {
    ensure_git_root(workspace).await?;

    let status = run_git_command(workspace, &["status", "--short"]).await?;
    let unstaged = run_git_command(
        workspace,
        &["diff", "--no-ext-diff", "--no-textconv", "--"],
    )
    .await?;
    let staged = run_git_command(
        workspace,
        &["diff", "--cached", "--no-ext-diff", "--no-textconv", "--"],
    )
    .await?;

    Ok(truncate_tool_output(format!(
        "status:\n{status}\nunstaged diff:\n{unstaged}\nstaged diff:\n{staged}"
    )))
}

async fn ensure_git_root(workspace: &Path) -> Result<()> {
    let root = run_git_command(workspace, &["rev-parse", "--show-toplevel"]).await?;
    let root = PathBuf::from(root.trim())
        .canonicalize()
        .context("could not resolve the Git repository root")?;
    if root != workspace {
        bail!("start kyledex from the Git repository root to use this tool");
    }
    Ok(())
}

async fn run_git_command(workspace: &Path, arguments: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .args(arguments)
        .current_dir(workspace)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .output()
        .await
        .context("could not run git")?;

    if !output.status.success() {
        bail!("{}", format_command_output(output));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

async fn run_git_apply(workspace: &Path, patch: &str, check: bool) -> Result<()> {
    let mut command = Command::new("git");
    command
        .arg("apply")
        .arg("--whitespace=nowarn")
        .current_dir(workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if check {
        command.arg("--check");
    }
    command.arg("-");

    let mut child = command.spawn().context("could not start git apply")?;
    let mut stdin = child.stdin.take().context("could not open git apply stdin")?;
    stdin
        .write_all(patch.as_bytes())
        .await
        .context("could not send patch to git apply")?;
    drop(stdin);

    let output = child
        .wait_with_output()
        .await
        .context("could not wait for git apply")?;
    if !output.status.success() {
        bail!("{}", format_command_output(output));
    }
    Ok(())
}

fn confirm(prompt: &str) -> Result<bool> {
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        bail!("approval requires an interactive terminal");
    }

    print!("{} [y/N] ", style(prompt).yellow().bold());
    io::stdout().flush()?;

    let mut answer = String::new();
    stdin.read_line(&mut answer)?;
    Ok(matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"))
}

fn validate_tool_input(value: &str, label: &str, maximum_bytes: usize) -> Result<()> {
    if value.trim().is_empty() {
        bail!("{label} is empty");
    }
    if value.len() > maximum_bytes {
        bail!("{label} exceeds the {maximum_bytes}-byte limit");
    }
    if value.contains('\0') || value.contains('\u{1b}') {
        bail!("{label} contains prohibited control characters");
    }
    Ok(())
}

fn format_command_output(output: Output) -> String {
    truncate_tool_output(format!(
        "exit code: {}\nstdout:\n{}\nstderr:\n{}",
        output
            .status
            .code()
            .map_or_else(|| "terminated by signal".to_owned(), |code| code.to_string()),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

fn truncate_tool_output(mut output: String) -> String {
    if output.len() <= 64 * 1024 {
        return output;
    }

    let mut boundary = 64 * 1024;
    while !output.is_char_boundary(boundary) {
        boundary -= 1;
    }
    output.truncate(boundary);
    output.push_str("\n[output truncated]");
    output
}

fn append_message(path: &Path, message: &Message) -> Result<()> {
    append_record(
        path,
        &SessionRecord::Message {
            timestamp: Utc::now(),
            role: message.role.clone(),
            content: message.content.clone(),
            tool_calls: message.tool_calls.clone(),
            tool_call_id: message.tool_call_id.clone(),
        },
    )
}

fn append_record(path: &Path, record: &SessionRecord) -> Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("could not open {}", path.display()))?;
    serde_json::to_writer(&mut file, record)?;
    writeln!(file)?;
    Ok(())
}

// let default_instructions = Message {
//     role: "system".to_owned(),
//     content: Some(
//         "Use as few tool calls as possible. Prefer targeted searches and small file reads. Avoid reading entire files unless necessary. Use fetch_url sparingly. Fetch only public HTTP or HTTPS URLs. Prefer one authoritative page over multiple pages. When you have enough information, stop calling tools and answer directly."
//             .to_owned(),
//     ),
//     tool_calls: Vec::new(),
//     tool_call_id: None,
// };
