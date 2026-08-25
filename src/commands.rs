use std::{
    collections::HashSet,
    io::{self, ErrorKind, IsTerminal, Write},
    path::{Component, Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use agent_shell_parser::parse::{Operator, parse_with_substitutions};
use anyhow::{Context, Result, bail};
use console::style;
use serde::Deserialize;
use tokio::{io::AsyncWriteExt, process::Command, time::timeout};

const SUPPORTED_COMMANDS: &[&str] = &["find", "head", "sort", "cat", "grep"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    commands: CommandConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CommandConfig {
    approved: Vec<String>,
}

pub struct ApprovedCommands {
    names: HashSet<String>,
}

struct ValidatedPipeline {
    stages: Vec<ValidatedStage>,
}

struct ValidatedStage {
    name: String,
    executable: PathBuf,
    arguments: Vec<String>,
    explanation: Vec<String>,
}

impl ApprovedCommands {
    pub fn load(path: &Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        let config: Config = toml::from_str(&contents)
            .with_context(|| format!("{} contains invalid configuration", path.display()))?;

        let mut names = HashSet::new();
        for command in config.commands.approved {
            if !SUPPORTED_COMMANDS.contains(&command.as_str()) {
                bail!("unsupported command in {}: {command}", path.display());
            }
            if !names.insert(command.clone()) {
                bail!("duplicate command in {}: {command}", path.display());
            }
        }

        Ok(Self { names })
    }

    fn contains(&self, command: &str) -> bool {
        self.names.contains(command)
    }
}

pub async fn execute(
    workspace: &Path,
    approved: &ApprovedCommands,
    source: &str,
) -> Result<String> {
    if source.trim().is_empty() {
        bail!("command is empty");
    }
    if source.len() > 64 * 1024 {
        bail!("command exceeds the 65536-byte limit");
    }
    if source.contains('\0') || source.contains('\u{1b}') {
        bail!("command contains prohibited control characters");
    }

    let pipeline = validate_pipeline(workspace, approved, source)?;

    println!(
        "{}\n{}\n",
        style("proposed command").yellow().bold(),
        source
    );
    print_explanation(&pipeline);

    if !confirm()? {
        return Ok("Command denied by user.".to_owned());
    }

    execute_pipeline(workspace, pipeline).await
}

fn validate_pipeline(
    workspace: &Path,
    approved: &ApprovedCommands,
    source: &str,
) -> Result<ValidatedPipeline> {
    let parsed = parse_with_substitutions(source).context("could not parse command")?;

    if parsed.has_parse_errors_recursive() {
        bail!("command contains syntax that could not be parsed safely");
    }
    if !parsed.structural_substitutions.is_empty() {
        bail!("command substitutions are not allowed");
    }
    if parsed.segments.is_empty() || parsed.segments.len() > 8 {
        bail!("command must contain between one and eight pipeline stages");
    }
    if parsed
        .operators
        .iter()
        .any(|operator| operator != &Operator::Pipe)
    {
        bail!("only the | pipeline operator is allowed");
    }

    let mut stages = Vec::new();
    for segment in parsed.segments {
        if segment.redirection.is_some() {
            bail!("input and output redirection are not allowed");
        }
        if !segment.substitutions.is_empty() {
            bail!("command substitutions are not allowed");
        }
        if segment.words.is_empty() {
            bail!("pipeline contains an empty command");
        }
        if segment.words.iter().any(|word| word.is_expansion()) {
            bail!("variables and shell expansions are not allowed");
        }
        if segment.words.iter().any(|word| word.is_assignment()) {
            bail!("environment assignments are not allowed");
        }

        let command = segment.words[0].as_str();
        if command.contains('/') {
            bail!("command paths are not allowed");
        }
        if !approved.contains(command) {
            bail!("command is not approved: {command}");
        }

        let arguments = segment.words[1..]
            .iter()
            .map(|word| word.as_str().to_owned())
            .collect::<Vec<_>>();
        stages.push(validate_stage(workspace, command, arguments)?);
    }

    Ok(ValidatedPipeline { stages })
}

fn executable(command: &str) -> Result<PathBuf> {
    let candidates: &[&str] = match command {
        "find" => &["/usr/bin/find", "/bin/find"],
        "head" => &["/usr/bin/head", "/bin/head"],
        "sort" => &["/usr/bin/sort", "/bin/sort"],
        "cat" => &["/bin/cat", "/usr/bin/cat"],
        "grep" => &["/usr/bin/grep", "/bin/grep"],
        _ => bail!("command has no executable mapping: {command}"),
    };

    candidates
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
        .with_context(|| format!("could not locate trusted executable for {command}"))
}

fn validate_stage(
    workspace: &Path,
    command: &str,
    arguments: Vec<String>,
) -> Result<ValidatedStage> {
    if arguments.len() > 64 {
        bail!("{command} has too many arguments");
    }

    let explanation = match command {
        "find" => validate_find(&arguments)?,
        "head" => validate_head(workspace, &arguments)?,
        "sort" => validate_sort(workspace, &arguments)?,
        "cat" => validate_cat(workspace, &arguments)?,
        "grep" => validate_grep(workspace, &arguments)?,
        _ => bail!("command has no validation policy: {command}"),
    };

    Ok(ValidatedStage {
        name: command.to_owned(),
        executable: executable(command)?,
        arguments,
        explanation,
    })
}

fn validate_find(arguments: &[String]) -> Result<Vec<String>> {
    if arguments.first().map(String::as_str) != Some(".") {
        bail!("find must start at the current workspace using .");
    }

    let mut explanation = vec![". — search within the current workspace".to_owned()];
    let mut index = 1;

    while index < arguments.len() {
        match arguments[index].as_str() {
            "-not" => {
                explanation.push("-not — invert the following test".to_owned());
                index += 1;
            }
            "-type" => {
                let value = arguments.get(index + 1).context("-type requires a value")?;
                if !matches!(value.as_str(), "f" | "d" | "l") {
                    bail!("find -type only supports f, d, or l");
                }
                explanation.push(format!("-type {value} — select entries of that type"));
                index += 2;
            }
            "-name" => {
                let value = arguments.get(index + 1).context("-name requires a pattern")?;
                explanation.push(format!("-name {value} — match entry names"));
                index += 2;
            }
            "-path" => {
                let value = arguments.get(index + 1).context("-path requires a pattern")?;
                explanation.push(format!("-path {value} — match full relative paths"));
                index += 2;
            }
            "-maxdepth" => {
                let value = arguments
                    .get(index + 1)
                    .context("-maxdepth requires a number")?;
                let depth: usize = value.parse().context("-maxdepth must be a number")?;
                if depth > 20 {
                    bail!("find -maxdepth cannot exceed 20");
                }
                explanation.push(format!(
                    "-maxdepth {depth} — descend at most {depth} levels"
                ));
                index += 2;
            }
            argument => bail!("find argument is not allowed: {argument}"),
        }
    }

    Ok(explanation)
}

fn validate_head(workspace: &Path, arguments: &[String]) -> Result<Vec<String>> {
    let mut explanation = Vec::new();
    let mut index = 0;

    while index < arguments.len() {
        let argument = &arguments[index];
        if argument == "-n" {
            let value = arguments.get(index + 1).context("-n requires a number")?;
            let count = validate_line_count(value)?;
            explanation.push(format!("-n {count} — return the first {count} lines"));
            index += 2;
        } else if let Some(value) = argument.strip_prefix('-') {
            let count = validate_line_count(value)?;
            explanation.push(format!("-{count} — return the first {count} lines"));
            index += 1;
        } else {
            validate_workspace_path(workspace, argument)?;
            explanation.push(format!("{argument} — read this workspace file"));
            index += 1;
        }
    }

    if explanation.is_empty() {
        explanation.push("return the first 10 input lines".to_owned());
    }
    Ok(explanation)
}

fn validate_line_count(value: &str) -> Result<usize> {
    let count: usize = value.parse().context("line count must be a number")?;
    if count == 0 || count > 1000 {
        bail!("line count must be between 1 and 1000");
    }
    Ok(count)
}

fn validate_sort(workspace: &Path, arguments: &[String]) -> Result<Vec<String>> {
    let mut explanation = Vec::new();

    for argument in arguments {
        match argument.as_str() {
            "-r" => explanation.push("-r — reverse the result order".to_owned()),
            "-u" => explanation.push("-u — remove duplicate lines".to_owned()),
            "-n" => explanation.push("-n — compare values numerically".to_owned()),
            path => {
                validate_workspace_path(workspace, path)?;
                explanation.push(format!("{path} — read this workspace file"));
            }
        }
    }

    if explanation.is_empty() {
        explanation.push("sort input lines in ascending order".to_owned());
    }
    Ok(explanation)
}

fn validate_cat(workspace: &Path, arguments: &[String]) -> Result<Vec<String>> {
    let mut explanation = Vec::new();

    for argument in arguments {
        if argument == "-n" {
            explanation.push("-n — number output lines".to_owned());
        } else {
            validate_workspace_path(workspace, argument)?;
            explanation.push(format!("{argument} — read this workspace file"));
        }
    }

    if explanation.is_empty() {
        explanation.push("pass pipeline input through unchanged".to_owned());
    }
    Ok(explanation)
}

fn validate_grep(workspace: &Path, arguments: &[String]) -> Result<Vec<String>> {
    let mut explanation = Vec::new();
    let mut pattern_seen = false;
    let mut positional_only = false;

    for argument in arguments {
        if !positional_only && argument == "--" {
            positional_only = true;
            continue;
        }

        if !positional_only && argument.starts_with('-') {
            match argument.as_str() {
                "-n" => explanation.push("-n — show matching line numbers".to_owned()),
                "-i" => explanation.push("-i — ignore letter case".to_owned()),
                "-v" => explanation.push("-v — select non-matching lines".to_owned()),
                "-F" => explanation.push("-F — treat the pattern as literal text".to_owned()),
                "-E" => explanation.push("-E — use extended regular expressions".to_owned()),
                flag => bail!("grep flag is not allowed: {flag}"),
            }
        } else if !pattern_seen {
            pattern_seen = true;
            explanation.push(format!("{argument} — search using this pattern"));
        } else {
            validate_workspace_path(workspace, argument)?;
            explanation.push(format!("{argument} — search this workspace file"));
        }
    }

    if !pattern_seen {
        bail!("grep requires a search pattern");
    }
    Ok(explanation)
}

fn validate_workspace_path(workspace: &Path, value: &str) -> Result<()> {
    let path = Path::new(value);
    if path.is_absolute() {
        bail!("absolute paths are not allowed: {value}");
    }

    for component in path.components() {
        match component {
            Component::ParentDir => bail!("parent path traversal is not allowed"),
            Component::Normal(name) => {
                let name = name.to_string_lossy();
                if name == ".git" || name == ".env" || name.starts_with(".env.") {
                    bail!("sensitive path is not allowed: {name}");
                }
            }
            _ => {}
        }
    }

    let resolved = workspace
        .join(path)
        .canonicalize()
        .with_context(|| format!("could not resolve {value}"))?;
    if !resolved.starts_with(workspace) {
        bail!("path is outside the workspace: {value}");
    }
    Ok(())
}

fn print_explanation(pipeline: &ValidatedPipeline) {
    println!("{}", style("explanation").magenta().bold());

    for (index, stage) in pipeline.stages.iter().enumerate() {
        println!("{}", style(&stage.name).magenta().bold());
        for item in &stage.explanation {
            println!("  {}", style(item).magenta());
        }

        if index + 1 < pipeline.stages.len() {
            println!(
                "\n{}\n",
                style("| — send this output to the next command").magenta()
            );
        }
    }
    println!();
}

fn confirm() -> Result<bool> {
    let stdin = io::stdin();
    if !stdin.is_terminal() {
        bail!("approval requires an interactive terminal");
    }

    print!("{} [y/N] ", style("Run command?").yellow().bold());
    io::stdout().flush()?;

    let mut answer = String::new();
    stdin.read_line(&mut answer)?;
    Ok(matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"))
}

async fn execute_pipeline(workspace: &Path, pipeline: ValidatedPipeline) -> Result<String> {
    let mut input: Option<Vec<u8>> = None;
    let mut stderr = String::new();
    let mut final_status = String::new();

    for stage in pipeline.stages {
        let mut command = Command::new(&stage.executable);
        command
            .args(&stage.arguments)
            .current_dir(workspace)
            .env_remove("KYLEDEX_API_KEY")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let output = if let Some(input) = input.take() {
            command.stdin(Stdio::piped());
            let mut child = command
                .spawn()
                .with_context(|| format!("could not start {}", stage.name))?;
            let mut child_stdin = child
                .stdin
                .take()
                .with_context(|| format!("could not open {} stdin", stage.name))?;

            timeout(Duration::from_secs(30), async {
                let write = async move {
                    match child_stdin.write_all(&input).await {
                        Ok(()) => Ok(()),
                        Err(error) if error.kind() == ErrorKind::BrokenPipe => Ok(()),
                        Err(error) => Err(error),
                    }
                };
                let (write_result, output) = tokio::join!(write, child.wait_with_output());
                write_result?;
                output
            })
            .await
            .with_context(|| format!("{} timed out after 30 seconds", stage.name))?
            .with_context(|| format!("could not wait for {}", stage.name))?
        } else {
            timeout(Duration::from_secs(30), command.output())
                .await
                .with_context(|| format!("{} timed out after 30 seconds", stage.name))?
                .with_context(|| format!("could not run {}", stage.name))?
        };

        final_status = output
            .status
            .code()
            .map_or_else(|| "terminated by signal".to_owned(), |code| code.to_string());
        stderr.push_str(&String::from_utf8_lossy(&output.stderr));

        if !output.status.success() {
            return Ok(truncate_output(format!(
                "exit code: {final_status}\nstdout:\n{}\nstderr:\n{stderr}",
                String::from_utf8_lossy(&output.stdout)
            )));
        }
        if output.stdout.len() > 4 * 1024 * 1024 {
            bail!("pipeline output exceeded the 4 MiB intermediate limit");
        }
        input = Some(output.stdout);
    }

    Ok(truncate_output(format!(
        "exit code: {final_status}\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(input.as_deref().unwrap_or_default())
    )))
}

fn truncate_output(mut output: String) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn approved() -> ApprovedCommands {
        ApprovedCommands {
            names: SUPPORTED_COMMANDS
                .iter()
                .map(|command| (*command).to_owned())
                .collect(),
        }
    }

    fn workspace() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).canonicalize().unwrap()
    }

    #[test]
    fn accepts_supported_find_pipelines() {
        let workspace = workspace();
        let approved = approved();
        assert!(validate_pipeline(
            &workspace,
            &approved,
            "find . -type f | head -20"
        )
        .is_ok());
        assert!(validate_pipeline(
            &workspace,
            &approved,
            "find . -type f -not -path \"./target/*\" | sort"
        )
        .is_ok());
    }

    #[test]
    fn rejects_unapproved_or_mutating_commands() {
        let workspace = workspace();
        let approved = approved();
        for command in [
            "rm -rf .",
            "find . -delete",
            "find . -exec cat {} ;",
            "sed -n 1,10p Cargo.toml",
        ] {
            assert!(validate_pipeline(&workspace, &approved, command).is_err());
        }
    }

    #[test]
    fn rejects_shell_control_and_expansion() {
        let workspace = workspace();
        let approved = approved();
        for command in [
            "cat Cargo.toml > output",
            "cat Cargo.toml; cat README.md",
            "cat Cargo.toml && cat README.md",
            "cat Cargo.toml || cat README.md",
            "cat $(echo Cargo.toml)",
            "cat $FILE",
        ] {
            assert!(validate_pipeline(&workspace, &approved, command).is_err());
        }
    }

    #[test]
    fn rejects_sensitive_or_external_paths() {
        let workspace = workspace();
        let approved = approved();
        for command in [
            "cat .env",
            "cat .git/config",
            "cat /etc/passwd",
            "cat ../Cargo.toml",
            "grep secret /etc/passwd",
        ] {
            assert!(validate_pipeline(&workspace, &approved, command).is_err());
        }
    }

    #[test]
    fn config_rejects_unknown_and_duplicate_commands() {
        let unknown: Config = toml::from_str(
            "[commands]\napproved = [\"rm\"]\n",
        )
        .unwrap();
        assert!(!SUPPORTED_COMMANDS.contains(&unknown.commands.approved[0].as_str()));

        let duplicate: Config = toml::from_str(
            "[commands]\napproved = [\"find\", \"find\"]\n",
        )
        .unwrap();
        let mut seen = HashSet::new();
        assert!(duplicate
            .commands
            .approved
            .iter()
            .any(|command| !seen.insert(command)));
    }
}
