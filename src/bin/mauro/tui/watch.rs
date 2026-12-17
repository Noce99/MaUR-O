//! The screen of a job that runs on its own: what it is doing now, how its
//! loss is going, and the buttons to pause or stop it.
//!
//! ```text
//! ┌ Commands ─────────┐┌ Loss ────────────────────────────────┐
//! │ p  pause          ││ ╷   ╷   ╷                            │
//! │ s  stop           ││ │╲  │   │                            │
//! │ Esc back          ││ │ ╲╶┴───┴──── train  ·  valid        │
//! └───────────────────┘└──────────────────────────────────────┘
//! ┌ Epoch 3/10 ────────────────────────────── iteration 1234 ┐
//! │██████████████████████                          46%       │
//! └──────────────────────────────────────────────────────────┘
//! ┌ Whole run ───────────────────────────────────────────────┐
//! │██████                                          12%       │
//! └──────────────────────────────────────────────────────────┘
//! ```
//!
//! Above the bars, while the job runs on a GPU, a bar of that GPU's memory
//! with its load, temperature and power in the title (see [`super::gpu`]).
//!
//! It owns nothing of the job: everything it shows is read from the job's
//! folder (see [`crate::jobs`]) and everything it asks is written there, so
//! closing it, or the whole interface, changes nothing about the job.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Chart, Dataset, Gauge, GraphType, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Wrap,
};
use ratatui::Frame;

use maur_o::net::monitor::{
    ClassIouPoint, Control, LossPoint, State, Status, ACCURACY_FILE, CLASS_IOU_FILE, LINE_IOU_FILE,
    LOSSES_FILE, MEAN_IOU_FILE, POINT_F1_FILE, SCALE_ERROR_FILE,
};

use super::form::{CHANGED_COLOR, DEFAULT_COLOR};
use super::gpu::{Gpu, Probe};
use super::Action;
use crate::defaults::{Parameter, Source};
use crate::jobs::{Health, Job};
use crate::net_web::{Phase, QueueEntry};

/// What the chart shows. Tab goes through the ones the run has numbers for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum View {
    Loss,
    Accuracy,
    /// How much of the lines the network found: only a run with a lines layer.
    LineIou,
    /// How well the network found the point symbols: only a run with a
    /// points layer.
    PointF1,
    /// How far out the network was about the density: only a run with a
    /// scale head.
    ScaleError,
    /// The mean over the classes of their IoU: only a run which reports it.
    MeanIou,
    /// The IoU of every class, a line each, at every validation: only a run
    /// which reports them.
    ClassIou,
}

/// The views in the order Tab goes through them.
const VIEWS: [View; 7] = [
    View::Loss,
    View::Accuracy,
    View::MeanIou,
    View::ClassIou,
    View::LineIou,
    View::PointF1,
    View::ScaleError,
];

/// The colours of the classes' lines, taken in turn.
const CLASS_COLORS: [Color; 12] = [
    Color::Cyan,
    Color::Yellow,
    Color::Green,
    Color::Magenta,
    Color::Red,
    Color::Blue,
    Color::LightCyan,
    Color::LightYellow,
    Color::LightGreen,
    Color::LightMagenta,
    Color::LightRed,
    Color::LightBlue,
];

impl View {
    /// What the chart is titled, and what it says there is none of yet.
    fn name(self) -> &'static str {
        match self {
            View::Loss => "Loss",
            View::Accuracy => "Accuracy (% right: of the pixels, or of the maps)",
            View::LineIou => "Line IoU (% of the lines found)",
            View::PointF1 => "Point F1 (% of the point symbols found, and found right)",
            View::ScaleError => "Scale error (% out about how dense the picture is)",
            View::MeanIou => "Mean IoU (% of each class found, averaged over the classes)",
            View::ClassIou => "IoU by class (% of each class found, at every validation)",
        }
    }

    fn short(self) -> &'static str {
        match self {
            View::Loss => "loss",
            View::Accuracy => "accuracy",
            View::LineIou => "line IoU",
            View::PointF1 => "point F1",
            View::ScaleError => "scale error",
            View::MeanIou => "mean IoU",
            View::ClassIou => "IoU by class",
        }
    }
}

/// The screen of one job.
pub struct Watch {
    job: Job,
    status: Option<Status>,
    health: Health,
    points: Vec<LossPoint>,
    /// The accuracy file's points (in %; the `loss` field holds the value).
    accuracy_points: Vec<LossPoint>,
    /// How much of the losses file has been read, and the unfinished line
    /// at the end of it.
    offset: u64,
    partial: String,
    /// The same for the accuracy file.
    accuracy_offset: u64,
    accuracy_partial: String,
    /// The line IoU file's points, where the run has a lines layer.
    line_points: Vec<LossPoint>,
    line_offset: u64,
    line_partial: String,
    /// The point F1 file's points, where the run has a points layer.
    point_f1_points: Vec<LossPoint>,
    point_f1_offset: u64,
    point_f1_partial: String,
    /// The scale error file's points, where the run has a scale head.
    scale_points: Vec<LossPoint>,
    scale_offset: u64,
    scale_partial: String,
    /// The mean IoU file's points, where the run reports one.
    mean_iou_points: Vec<LossPoint>,
    mean_iou_offset: u64,
    mean_iou_partial: String,
    /// The class IoU file's points, where the run reports them.
    class_iou_points: Vec<ClassIouPoint>,
    class_iou_offset: u64,
    class_iou_partial: String,
    /// What the chart shows (Tab).
    view: View,
    /// `s` pressed once, and waiting to be pressed again.
    confirming: bool,
    /// What the last command did, if it went wrong.
    message: Option<String>,
    /// Asks the driver what the GPUs are doing.
    gpu: Probe,
    /// The machine this screen is drawn on: the driver's answer is about its
    /// GPUs, and a job's process id about the machine the job is on.
    here: Option<String>,
    /// What the job was started with, where it wrote that down.
    parameters: Option<Vec<Parameter>>,
    /// How far down the parameters panel is scrolled, in rows.
    parameters_scroll: usize,
}

impl Watch {
    /// The screen of `job`, read once straight away.
    pub fn new(job: Job) -> Self {
        let parameters = job.parameters();
        let mut watch = Self {
            health: job.health(),
            status: job.status(),
            job,
            points: Vec::new(),
            accuracy_points: Vec::new(),
            offset: 0,
            partial: String::new(),
            accuracy_offset: 0,
            accuracy_partial: String::new(),
            line_points: Vec::new(),
            line_offset: 0,
            line_partial: String::new(),
            point_f1_points: Vec::new(),
            point_f1_offset: 0,
            point_f1_partial: String::new(),
            scale_points: Vec::new(),
            scale_offset: 0,
            scale_partial: String::new(),
            mean_iou_points: Vec::new(),
            mean_iou_offset: 0,
            mean_iou_partial: String::new(),
            class_iou_points: Vec::new(),
            class_iou_offset: 0,
            class_iou_partial: String::new(),
            here: maur_o::net::monitor::hostname(),
            view: View::Loss,
            confirming: false,
            message: None,
            gpu: Probe::start(),
            parameters,
            parameters_scroll: 0,
        };
        watch.read_losses();
        watch
    }

    /// Takes in what the job wrote since the last tick.
    pub fn tick(&mut self) {
        self.status = self.job.status();
        self.health = self.job.health();
        self.read_losses();
    }

    fn read_losses(&mut self) {
        read_points(
            &self.job.dir.join(LOSSES_FILE),
            &mut self.offset,
            &mut self.partial,
            &mut self.points,
        );
        read_points(
            &self.job.dir.join(ACCURACY_FILE),
            &mut self.accuracy_offset,
            &mut self.accuracy_partial,
            &mut self.accuracy_points,
        );
        read_points(
            &self.job.dir.join(LINE_IOU_FILE),
            &mut self.line_offset,
            &mut self.line_partial,
            &mut self.line_points,
        );
        read_points(
            &self.job.dir.join(POINT_F1_FILE),
            &mut self.point_f1_offset,
            &mut self.point_f1_partial,
            &mut self.point_f1_points,
        );
        read_points(
            &self.job.dir.join(SCALE_ERROR_FILE),
            &mut self.scale_offset,
            &mut self.scale_partial,
            &mut self.scale_points,
        );
        read_points(
            &self.job.dir.join(MEAN_IOU_FILE),
            &mut self.mean_iou_offset,
            &mut self.mean_iou_partial,
            &mut self.mean_iou_points,
        );
        read_lines(
            &self.job.dir.join(CLASS_IOU_FILE),
            &mut self.class_iou_offset,
            &mut self.class_iou_partial,
            &mut self.class_iou_points,
            ClassIouPoint::parse,
        );
    }

    /// The numbers behind a view: none for the IoU by class, whose numbers
    /// are [`Watch::class_series`].
    fn points_of(&self, view: View) -> &[LossPoint] {
        match view {
            View::Loss => &self.points,
            View::Accuracy => &self.accuracy_points,
            View::LineIou => &self.line_points,
            View::PointF1 => &self.point_f1_points,
            View::ScaleError => &self.scale_points,
            View::MeanIou => &self.mean_iou_points,
            View::ClassIou => &[],
        }
    }

    /// The views the run has anything for, in the order Tab goes through
    /// them: the loss always, the others once their first number is in.
    fn views(&self) -> Vec<View> {
        VIEWS
            .into_iter()
            .filter(|&v| match v {
                View::Loss => true,
                View::ClassIou => !self.class_iou_points.is_empty(),
                v => !self.points_of(v).is_empty(),
            })
            .collect()
    }

    /// Every class's IoU at the end of every validation, in the order the
    /// classes first came: the validation's steps weighted by the pixels of
    /// the class's union, which is the class's IoU over the whole pass. The
    /// points are at the step the epoch ended on, as the loss's are.
    fn class_series(&self) -> Vec<(String, Vec<(f64, f64)>)> {
        let mut classes: Vec<String> = Vec::new();
        for point in &self.class_iou_points {
            if !classes.contains(&point.class) {
                classes.push(point.class.clone());
            }
        }
        classes
            .into_iter()
            .map(|class| {
                let mut line: Vec<(f64, f64)> = Vec::new();
                let of_class: Vec<&ClassIouPoint> = self
                    .class_iou_points
                    .iter()
                    .filter(|p| p.validation && p.class == class)
                    .collect();
                let epochs = of_class.iter().map(|p| p.epoch).max().unwrap_or(0);
                for epoch in 1..=epochs {
                    let (mut sum, mut pixels, mut at) = (0.0, 0usize, 0usize);
                    for p in of_class.iter().filter(|p| p.epoch == epoch) {
                        sum += p.iou * p.pixels as f64;
                        pixels += p.pixels;
                        at = at.max(p.iteration);
                    }
                    if pixels > 0 {
                        line.push((at as f64, sum / pixels as f64));
                    }
                }
                (class, line)
            })
            .collect()
    }

    /// The view after the current one.
    fn next_view(&self) -> View {
        let views = self.views();
        let at = views.iter().position(|&v| v == self.view).unwrap_or(0);
        views[(at + 1) % views.len()]
    }

    fn running(&self) -> bool {
        matches!(self.health, Health::Alive(_) | Health::Waiting)
    }

    /// Whether the job is a server (`mauro net web`): no epochs, no losses,
    /// nothing to pause, and an address to open.
    fn server(&self) -> bool {
        self.job.kind == crate::jobs::SERVER
    }

    /// The addresses a server printed when it started listening.
    fn addresses(&self) -> Vec<String> {
        let text = std::fs::read_to_string(self.job.dir.join("output.log")).unwrap_or_default();
        text.lines()
            .filter_map(|line| {
                let at = line.find("http://")?;
                let rest = &line[at..];
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                Some(rest[..end].to_string())
            })
            // Where it listens, which is not an address to open.
            .filter(|address| !address.contains("//0.0.0.0") && !address.contains("//[::]"))
            .take(3)
            .collect()
    }

    pub fn handle(&mut self, key: KeyEvent) -> Action {
        let confirming = std::mem::take(&mut self.confirming);
        self.message = None;
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') | KeyCode::Left => return Action::Back,
            KeyCode::Tab | KeyCode::BackTab if !self.server() => self.view = self.next_view(),
            // The parameters panel's scroll: clamped to what there is when
            // it is drawn, where the panel's height is known.
            KeyCode::Up => self.parameters_scroll = self.parameters_scroll.saturating_sub(1),
            KeyCode::Down => self.parameters_scroll += 1,
            KeyCode::PageUp => self.parameters_scroll = self.parameters_scroll.saturating_sub(10),
            KeyCode::PageDown => self.parameters_scroll += 10,
            KeyCode::Home => self.parameters_scroll = 0,
            KeyCode::End => self.parameters_scroll = usize::MAX / 2,
            KeyCode::Char('p') | KeyCode::Char(' ') if self.running() && !self.server() => {
                let paused = matches!(self.health, Health::Alive(State::Paused));
                let control = if paused { Control::Run } else { Control::Pause };
                if let Err(e) = self.job.ask(control) {
                    self.message = Some(format!("cannot reach the job: {e}"));
                }
            }
            KeyCode::Char('s') if self.running() => {
                if confirming {
                    if let Err(e) = self.job.ask(Control::Stop) {
                        self.message = Some(format!("cannot reach the job: {e}"));
                    }
                } else {
                    self.confirming = true;
                }
            }
            KeyCode::Char('x') if !self.running() => {
                if let Err(e) = self.job.forget() {
                    self.message = Some(format!("cannot forget the job: {e}"));
                } else {
                    return Action::Back;
                }
            }
            _ => {}
        }
        Action::None
    }

    pub fn draw(&mut self, frame: &mut Frame) {
        if self.server() {
            let [left, output] = Layout::horizontal([Constraint::Length(46), Constraint::Min(20)])
                .areas(frame.area());
            self.draw_left(frame, left);
            let queue = QueueEntry::read_all(&self.job.dir);
            let wanted = 2
                + queue.len().max(1) as u16
                + 3 * u16::from(queue.iter().any(|e| e.phase == Phase::Running));
            let [queue_area, output] = Layout::vertical([
                Constraint::Length(wanted.min(output.height.saturating_sub(6).max(5))),
                Constraint::Min(4),
            ])
            .areas(output);
            draw_queue(frame, queue_area, &queue);
            self.draw_output(frame, output);
            return;
        }
        let panel = self.gpu_panel();
        let gpu_height = match &panel {
            GpuPanel::Hidden => 0,
            GpuPanel::Note(_) => 3,
            GpuPanel::Gpus(rows) => 3 * rows.len() as u16,
        };
        let [top, gpu, epoch, whole] = Layout::vertical([
            Constraint::Min(8),
            Constraint::Length(gpu_height),
            Constraint::Length(3),
            Constraint::Length(3),
        ])
        .areas(frame.area());
        let [left, loss] =
            Layout::horizontal([Constraint::Length(46), Constraint::Min(20)]).areas(top);
        self.draw_left(frame, left);
        self.draw_loss(frame, loss);
        draw_gpu(frame, gpu, &panel);
        self.draw_bars(frame, epoch, whole);
    }

    /// What a job prints, its last lines: a server's requests and readings.
    fn draw_output(&self, frame: &mut Frame, area: Rect) {
        let lines: Vec<Line> = self
            .job
            .output_tail(area.height.saturating_sub(2) as usize)
            .into_iter()
            .map(Line::from)
            .collect();
        frame.render_widget(
            Paragraph::new(lines).block(Block::bordered().title(" Output ")),
            area,
        );
    }

    /// The commands, and under them the parameters.
    fn draw_left(&mut self, frame: &mut Frame, left: Rect) {
        // The commands as tall as they are, leaving the parameters at least
        // a few rows; the parameters the rest.
        let commands_lines = self.commands_lines();
        let wanted = commands_lines
            .iter()
            .map(|l| {
                l.width()
                    .max(1)
                    .div_ceil(left.width.saturating_sub(2).max(1) as usize)
            })
            .sum::<usize>() as u16
            + 2;
        let [commands, parameters] = Layout::vertical([
            Constraint::Length(wanted.min(left.height.saturating_sub(5))),
            Constraint::Min(0),
        ])
        .areas(left);
        frame.render_widget(
            Paragraph::new(commands_lines)
                .wrap(Wrap { trim: false })
                .block(Block::bordered().title(" Commands ")),
            commands,
        );
        self.draw_parameters(frame, parameters);
    }

    /// What to show of the GPUs: the ones the job holds memory on, a word
    /// where it holds none, and nothing where there is no driver to ask or
    /// the job is over.
    fn gpu_panel(&self) -> GpuPanel {
        if !self.running() {
            return GpuPanel::Hidden;
        }
        if let Some(there) = self.elsewhere() {
            return GpuPanel::Note(format!(
                "this job runs on {there}: its GPU cannot be seen from here"
            ));
        }
        let snapshot = self.gpu.snapshot();
        if !snapshot.available {
            return GpuPanel::Hidden;
        }
        let Some(pid) = self.status.as_ref().and_then(|status| status.pid) else {
            return GpuPanel::Hidden;
        };
        let found = snapshot.of_process(pid);
        if found.is_empty() {
            return GpuPanel::Note(
                "this job holds no memory on any GPU: it runs on the CPU, or the driver does \
                 not list it as a compute process"
                    .to_string(),
            );
        }
        GpuPanel::Gpus(
            found
                .into_iter()
                .map(|(gpu, job)| GpuRow::of(gpu, job))
                .collect(),
        )
    }

    /// The machine the job runs on, where that is not this one.
    fn elsewhere(&self) -> Option<&str> {
        let there = self
            .status
            .as_ref()
            .and_then(|status| status.host.as_deref())
            .or(self.job.host.as_deref())?;
        (self.here.as_deref() != Some(there)).then_some(there)
    }

    fn state_line(&self) -> (String, Color) {
        match &self.health {
            Health::Waiting => ("Starting…".into(), Color::Cyan),
            Health::Lost => ("Lost: nothing heard from it for a while".into(), Color::Red),
            Health::Alive(State::Paused) => ("Paused".into(), Color::Yellow),
            Health::Alive(State::Stopping) => ("Stopping…".into(), Color::Yellow),
            Health::Alive(State::Starting) => ("Starting…".into(), Color::Cyan),
            Health::Alive(_) => ("Running".into(), Color::Green),
            Health::Over(State::Finished) => ("Finished".into(), Color::Green),
            Health::Over(State::Stopped) => ("Stopped".into(), Color::Yellow),
            Health::Over(_) => ("Failed".into(), Color::Red),
        }
    }

    /// What the job was started with, one option a row, read only; scrolled
    /// with ↑ ↓, a bar at the side where they do not all fit.
    fn draw_parameters(&mut self, frame: &mut Frame, area: Rect) {
        let block = Block::bordered().title(" Parameters · ↑↓ scroll ");
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let Some(parameters) = &self.parameters else {
            frame.render_widget(
                Paragraph::new("Not recorded: the job was started before they were.")
                    .dim()
                    .wrap(Wrap { trim: true }),
                inner,
            );
            return;
        };
        let height = inner.height as usize;
        let overflow = parameters.len().saturating_sub(height);
        self.parameters_scroll = self.parameters_scroll.min(overflow);
        let name_width = parameters
            .iter()
            .map(|p| p.name.chars().count())
            .max()
            .unwrap_or(0)
            .min(inner.width as usize / 2);
        let lines: Vec<Line> = parameters
            .iter()
            .skip(self.parameters_scroll)
            .take(height)
            .map(|p| {
                let (value, style) = match p.source {
                    Source::CommandLine => (p.value.clone(), Style::new().fg(CHANGED_COLOR)),
                    Source::Default => (p.value.clone(), Style::new().fg(DEFAULT_COLOR)),
                    Source::Unset => ("—".to_string(), Style::new().dim()),
                };
                Line::from(vec![
                    Span::raw(format!("{:<name_width$} ", p.name)).bold(),
                    Span::styled(value, style),
                ])
            })
            .collect();
        // Room for the bar where it is wanted.
        let text = if overflow > 0 {
            Rect {
                width: inner.width.saturating_sub(1),
                ..inner
            }
        } else {
            inner
        };
        frame.render_widget(Paragraph::new(lines), text);
        if overflow > 0 {
            let mut state = ScrollbarState::new(overflow + 1).position(self.parameters_scroll);
            frame.render_stateful_widget(
                Scrollbar::new(ScrollbarOrientation::VerticalRight)
                    .begin_symbol(None)
                    .end_symbol(None),
                inner,
                &mut state,
            );
        }
    }

    fn commands_lines(&self) -> Vec<Line<'static>> {
        let (state, color) = self.state_line();
        let mut lines = vec![
            Line::from(Span::styled(state, Style::new().fg(color).bold())),
            Line::from(self.job.command.clone()).dim(),
        ];
        let host = self
            .status
            .as_ref()
            .and_then(|status| status.host.clone())
            .or_else(|| self.job.host.clone());
        let place = match (host, &self.job.slurm) {
            // A paused job keeps its allocation, and its hours go on counting.
            (Some(host), Some(slurm)) => Some(format!(
                "Slurm job {slurm} on {host}: a pause keeps the allocation"
            )),
            (None, Some(slurm)) => Some(format!("Slurm job {slurm}: a pause keeps the allocation")),
            (Some(host), None) if self.here.as_deref() != Some(host.as_str()) => {
                Some(format!("on {host}"))
            }
            _ => None,
        };
        if let Some(place) = place {
            lines.push(Line::from(place).dim());
        }
        if self.server() {
            for address in self.addresses() {
                lines.push(Line::from(format!("open {address}")).cyan());
            }
        }
        if let Some(status) = self.status.as_ref().filter(|_| !self.server()) {
            if let Some(run) = &status.run {
                lines.push(Line::from(format!("run: {}", run.display())).dim());
            }
            let loss = |value: Option<f64>| value.map_or("—".to_string(), |v| format!("{v:.4}"));
            lines.push(Line::from(format!(
                "loss: train {} · valid {}",
                loss(status.train_loss),
                loss(status.valid_loss)
            )));
            let last = |points: &[LossPoint], validation: bool| {
                points
                    .iter()
                    .rev()
                    .find(|p| p.validation == validation)
                    .map_or("—".to_string(), |p| format!("{:.2}%", p.loss))
            };
            for view in [
                View::Accuracy,
                View::MeanIou,
                View::LineIou,
                View::PointF1,
                View::ScaleError,
            ] {
                let points = self.points_of(view);
                if !points.is_empty() {
                    lines.push(Line::from(format!(
                        "{}: train {} · valid {}",
                        view.short(),
                        last(points, false),
                        last(points, true)
                    )));
                }
            }
            let latest: Vec<String> = self
                .class_series()
                .into_iter()
                .filter_map(|(class, line)| {
                    line.last().map(|&(_, iou)| format!("{class} {iou:.1}%"))
                })
                .collect();
            if !latest.is_empty() {
                lines.push(Line::from(format!(
                    "IoU by class (valid): {}",
                    latest.join(" · ")
                )));
            }
            if let Some(message) = &status.message {
                lines.push(Line::styled(message.clone(), Style::new().fg(Color::Red)));
            }
        }
        if let Some(message) = self
            .status
            .as_ref()
            .filter(|_| self.server())
            .and_then(|status| status.message.clone())
        {
            lines.push(Line::styled(message, Style::new().fg(Color::Red)));
        }
        if matches!(self.health, Health::Over(State::Failed) | Health::Lost) {
            for line in self.job.output_tail(4) {
                lines.push(Line::from(line).dim());
            }
        }
        lines.push(Line::raw(""));
        let key = |k: &'static str, what: String| {
            Line::from(vec![Span::raw(format!(" {k:<5}")).bold(), Span::raw(what)])
        };
        if self.running() && self.server() {
            lines.push(key(
                "s",
                if self.confirming {
                    "press s again to stop; anything else cancels".into()
                } else {
                    "stop the server".into()
                },
            ));
        } else if self.running() {
            let paused = matches!(self.health, Health::Alive(State::Paused));
            lines.push(key("p", if paused { "resume" } else { "pause" }.into()));
            lines.push(key(
                "s",
                if self.confirming {
                    "press s again to stop; anything else cancels".into()
                } else {
                    "stop, keeping what it has".into()
                },
            ));
        } else {
            lines.push(key("x", "forget this job (the run's files stay)".into()));
        }
        if !self.server() {
            lines.push(key("Tab", format!("show the {}", self.next_view().short())));
        }
        lines.push(key(
            "Esc",
            "back — the job goes on without this screen".into(),
        ));
        lines.push(key("↑↓", "scroll the parameters".into()));
        if let Some(message) = &self.message {
            lines.push(Line::styled(message.clone(), Style::new().fg(Color::Red)));
        }
        lines
    }

    /// The training loss as at most `buckets` averaged points, the
    /// validation loss as a point per epoch, and where the epochs end.
    fn series(&self, points: &[LossPoint], buckets: usize) -> Series {
        let train: Vec<&LossPoint> = points.iter().filter(|p| !p.validation).collect();
        let per = train.len().div_ceil(buckets.max(1)).max(1);
        let train_line = train
            .chunks(per)
            .map(|chunk| {
                let n = chunk.len() as f64;
                (
                    chunk.iter().map(|p| p.iteration as f64).sum::<f64>() / n,
                    chunk.iter().map(|p| p.loss).sum::<f64>() / n,
                )
            })
            .collect();

        // One point per epoch, at the step the epoch ended on.
        let mut valid_points: Vec<(f64, f64)> = Vec::new();
        let epochs = points.iter().map(|p| p.epoch).max().unwrap_or(0);
        for epoch in 1..=epochs {
            let of_epoch: Vec<&LossPoint> = points
                .iter()
                .filter(|p| p.validation && p.epoch == epoch)
                .collect();
            if of_epoch.is_empty() {
                continue;
            }
            let mean = of_epoch.iter().map(|p| p.loss).sum::<f64>() / of_epoch.len() as f64;
            let at = of_epoch.iter().map(|p| p.iteration).max().unwrap_or(0);
            valid_points.push((at as f64, mean));
        }

        // The step each epoch began at: where the one before it ended.
        let mut starts: Vec<f64> = Vec::new();
        for epoch in 2..=epochs {
            if let Some(first) = train.iter().find(|p| p.epoch == epoch) {
                starts.push(first.iteration as f64);
            }
        }
        Series {
            train: train_line,
            valid: valid_points,
            epoch_ends: starts,
        }
    }

    fn draw_loss(&self, frame: &mut Frame, area: Rect) {
        if self.view == View::ClassIou {
            self.draw_class_iou(frame, area);
            return;
        }
        let (name, points) = (self.view.name(), self.points_of(self.view));
        let block = Block::bordered().title(format!(" {name} · Tab switches "));
        let inner = block.inner(area);
        let series = self.series(points, inner.width.saturating_sub(8) as usize * 2);
        if series.train.is_empty() {
            frame.render_widget(
                Paragraph::new(format!(
                    "No {} yet: the first steps are still being taken.",
                    self.view.short()
                ))
                .dim()
                .block(block),
                area,
            );
            return;
        }

        let all = series.train.iter().chain(&series.valid);
        let low = all.clone().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let high = all.clone().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let pad = ((high - low) * 0.05).max(1e-6);
        let (low, high) = (low - pad, high + pad);
        let last = all.map(|p| p.0).fold(1.0, f64::max);

        // A line for every epoch where they are far enough apart to read:
        // every one, then every fifth, every tenth, and so on.
        let columns = inner.width.saturating_sub(8).max(1) as f64;
        let ends = &series.epoch_ends;
        let wanted = |every: usize| ends.len() / every.max(1);
        let every = [1, 5, 10, 25, 50, 100, 250, 500, 1000]
            .into_iter()
            .find(|&e| (wanted(e) as f64) * 4.0 <= columns)
            .unwrap_or(1000);
        let lines: Vec<[(f64, f64); 2]> = ends
            .iter()
            .enumerate()
            // `ends[0]` is where epoch 1 ended.
            .filter(|(i, _)| (i + 1) % every == 0)
            .map(|(_, &x)| [(x, low), (x, high)])
            .collect();

        let mut datasets: Vec<Dataset> = lines
            .iter()
            .map(|line| {
                Dataset::default()
                    .marker(Marker::Braille)
                    .graph_type(GraphType::Line)
                    .style(Style::new().fg(Color::DarkGray))
                    .data(line)
            })
            .collect();
        datasets.push(
            Dataset::default()
                .name("train")
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(Color::Cyan))
                .data(&series.train),
        );
        if !series.valid.is_empty() {
            datasets.push(
                Dataset::default()
                    .name("valid")
                    .marker(Marker::Dot)
                    .graph_type(GraphType::Line)
                    .style(Style::new().fg(Color::Yellow))
                    .data(&series.valid),
            );
        }

        let chart = Chart::new(datasets)
            .block(block)
            .x_axis(
                Axis::default()
                    .title("step")
                    .bounds([0.0, last])
                    .labels(["0".to_string(), format!("{last:.0}")]),
            )
            .y_axis(
                Axis::default()
                    .bounds([low, high])
                    .labels([format!("{low:.3}"), format!("{high:.3}")]),
            );
        frame.render_widget(chart, area);
    }

    /// The IoU of every class at every validation, a coloured line each,
    /// named in the legend.
    fn draw_class_iou(&self, frame: &mut Frame, area: Rect) {
        let block = Block::bordered().title(format!(" {} · Tab switches ", self.view.name()));
        let classes = self.class_series();
        if classes.iter().all(|(_, line)| line.is_empty()) {
            frame.render_widget(
                Paragraph::new(
                    "No IoU by class yet: it has a point per class at the end of every \
                     validation.",
                )
                .dim()
                .block(block),
                area,
            );
            return;
        }
        let values = classes.iter().flat_map(|(_, line)| line.iter());
        let low = values.clone().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let high = values
            .clone()
            .map(|p| p.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let pad = ((high - low) * 0.05).max(0.5);
        let (low, high) = ((low - pad).max(0.0), (high + pad).min(100.0));
        let last = values.map(|p| p.0).fold(1.0, f64::max);
        let datasets: Vec<Dataset> = classes
            .iter()
            .zip(CLASS_COLORS.iter().cycle())
            .map(|((class, line), &color)| {
                Dataset::default()
                    .name(class.clone())
                    .marker(Marker::Braille)
                    .graph_type(GraphType::Line)
                    .style(Style::new().fg(color))
                    .data(line)
            })
            .collect();
        let chart = Chart::new(datasets)
            .block(block)
            // The legend is the point of the chart, so it is shown however
            // much of it it takes.
            .hidden_legend_constraints((Constraint::Percentage(100), Constraint::Percentage(100)))
            .x_axis(
                Axis::default()
                    .title("step")
                    .bounds([0.0, last])
                    .labels(["0".to_string(), format!("{last:.0}")]),
            )
            .y_axis(
                Axis::default()
                    .bounds([low, high])
                    .labels([format!("{low:.1}%"), format!("{high:.1}%")]),
            );
        frame.render_widget(chart, area);
    }

    fn draw_bars(&self, frame: &mut Frame, epoch_area: Rect, whole_area: Rect) {
        let status = self.status.clone().unwrap_or_default();
        let phase = if status.validating {
            "validating"
        } else {
            "training"
        };
        let title = if status.epochs == 0 {
            " Epoch ".to_string()
        } else {
            format!(" Epoch {}/{} · {phase} ", status.epoch, status.epochs)
        };
        let epoch_block = Block::bordered()
            .title(title)
            .title(Line::from(format!(" iteration {} ", status.iteration)).right_aligned());
        let fraction = status.epoch_fraction();
        frame.render_widget(bar(fraction, epoch_block, Color::Cyan), epoch_area);

        let whole_block = Block::bordered().title(" Whole run ");
        frame.render_widget(
            bar(status.overall_fraction(), whole_block, Color::Green),
            whole_area,
        );
    }
}

/// What the strip of GPU bars holds.
enum GpuPanel {
    Hidden,
    Note(String),
    Gpus(Vec<GpuRow>),
}

/// One GPU's bar: its title says how busy it is, the bar how full.
struct GpuRow {
    title: String,
    fraction: f64,
    label: String,
}

impl GpuRow {
    fn of(gpu: &Gpu, job: Option<u64>) -> GpuRow {
        let mut title = format!(
            " GPU {} · {}",
            gpu.index,
            gpu.name.trim_start_matches("NVIDIA ")
        );
        if let Some(load) = gpu.utilization {
            title.push_str(&format!(" · load {load}%"));
        }
        if let Some(degrees) = gpu.temperature {
            title.push_str(&format!(" · {degrees} °C"));
        }
        match (gpu.power, gpu.power_limit) {
            (Some(power), Some(limit)) => title.push_str(&format!(" · {power:.0}/{limit:.0} W")),
            (Some(power), None) => title.push_str(&format!(" · {power:.0} W")),
            _ => {}
        }
        if let Some(clock) = gpu.clock {
            title.push_str(&format!(" · {clock} MHz"));
        }
        title.push(' ');

        let (used, total) = (gpu.memory_used.unwrap_or(0), gpu.memory_total.unwrap_or(0));
        let fraction = if total == 0 {
            0.0
        } else {
            used as f64 / total as f64
        };
        let mut label = format!("{used} / {total} MiB ({:.0}%)", fraction * 100.0);
        if let Some(job) = job {
            label.push_str(&format!(" · this job {job} MiB"));
        }
        GpuRow {
            title,
            fraction,
            label,
        }
    }
}

/// Draws the GPU strip into `area`, three lines to each GPU.
fn draw_gpu(frame: &mut Frame, area: Rect, panel: &GpuPanel) {
    match panel {
        GpuPanel::Hidden => {}
        GpuPanel::Note(note) => frame.render_widget(
            Paragraph::new(Line::from(note.clone()).dim())
                .wrap(Wrap { trim: true })
                .block(Block::bordered().title(" GPU ")),
            area,
        ),
        GpuPanel::Gpus(rows) => {
            let slots = Layout::vertical(rows.iter().map(|_| Constraint::Length(3))).split(area);
            for (row, slot) in rows.iter().zip(slots.iter()) {
                // Green while there is room, then the colours of a warning:
                // a GPU out of memory ends a run without a word of why.
                let color = match row.fraction {
                    f if f < 0.7 => Color::Green,
                    f if f < 0.9 => Color::Yellow,
                    _ => Color::Red,
                };
                let mut gauge = bar(
                    row.fraction,
                    Block::bordered().title(row.title.clone()),
                    color,
                );
                gauge = gauge.label(row.label.clone());
                frame.render_widget(gauge, *slot);
            }
        }
    }
}

/// What the chart draws.
struct Series {
    train: Vec<(f64, f64)>,
    valid: Vec<(f64, f64)>,
    /// The step each epoch after the first began at, so the first is where
    /// epoch one ended.
    epoch_ends: Vec<f64>,
}

/// Reads what `path` gained since `offset` into `points`, whole lines only
/// (the job may be midway through writing one).
fn read_points(
    path: &std::path::Path,
    offset: &mut u64,
    partial: &mut String,
    points: &mut Vec<LossPoint>,
) {
    read_lines(path, offset, partial, points, LossPoint::parse);
}

/// [`read_points`] for a file of any kind of line, read by `parse`.
fn read_lines<T>(
    path: &std::path::Path,
    offset: &mut u64,
    partial: &mut String,
    points: &mut Vec<T>,
    parse: fn(&str) -> Option<T>,
) {
    let Ok(mut file) = File::open(path) else {
        return;
    };
    if file.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut text = String::new();
    if file.read_to_string(&mut text).is_err() {
        return;
    }
    *offset += text.len() as u64;
    partial.push_str(&text);
    if let Some(end) = partial.rfind('\n') {
        let whole: String = partial.drain(..=end).collect();
        points.extend(whole.lines().filter_map(parse));
    }
}

/// A bar `fraction` full, with the percentage written in the middle.
/// A server's queue: the reading going as a bar, then those waiting in
/// their order, then the latest that are over.
fn draw_queue(frame: &mut Frame, area: Rect, queue: &[QueueEntry]) {
    let waiting = queue.iter().filter(|e| e.phase == Phase::Queued).count();
    let title = format!(" Queue · {waiting} waiting ");
    let block = Block::bordered().title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if queue.is_empty() {
        frame.render_widget(
            Paragraph::new("Nothing asked for yet: press Inference on the page.").dim(),
            inner,
        );
        return;
    }
    let mut rest = inner;
    if let Some(going) = queue.iter().find(|e| e.phase == Phase::Running) {
        let [gauge, below] =
            Layout::vertical([Constraint::Length(3), Constraint::Min(0)]).areas(rest);
        let title = format!(
            " #{} {} · {} · {:.0} s ",
            going.id, going.name, going.run, going.elapsed
        );
        frame.render_widget(
            bar(going.fraction, Block::bordered().title(title), Color::Green).label(format!(
                "{} {:.0}%",
                going.stage,
                going.fraction * 100.0
            )),
            gauge,
        );
        rest = below;
    }
    let mut ahead = 0;
    let lines: Vec<Line> = queue
        .iter()
        .filter(|e| e.phase != Phase::Running)
        .map(|e| {
            let (mark, color, what) = match e.phase {
                Phase::Queued => {
                    ahead += 1;
                    let what = format!("waiting, {} ahead, {:.0} s", ahead, e.elapsed);
                    ("◌", Color::Cyan, what)
                }
                Phase::Done => ("✓", Color::Green, format!("read in {:.0} s", e.elapsed)),
                Phase::Cancelled => ("■", Color::Yellow, "cancelled".to_string()),
                _ => ("✗", Color::Red, format!("failed after {:.0} s", e.elapsed)),
            };
            Line::from(vec![
                Span::styled(format!("{mark} "), Style::new().fg(color)),
                Span::raw(format!("#{} {} · {} · ", e.id, e.name, e.run)),
                Span::raw(what).dim(),
                Span::raw(format!(" · {}", e.from)).dim(),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), rest);
}

fn bar(fraction: f64, block: Block<'_>, color: Color) -> Gauge<'_> {
    Gauge::default()
        .block(block)
        .gauge_style(Style::new().fg(color).bg(Color::DarkGray))
        .ratio(fraction.clamp(0.0, 1.0))
        .label(format!("{:.0}%", fraction * 100.0))
        .use_unicode(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job_in(dir: &std::path::Path) -> Job {
        std::fs::write(
            dir.join("job"),
            "kind=Training\ncommand=mauro net train d\n",
        )
        .unwrap();
        Job {
            id: "x".into(),
            kind: "Training".into(),
            command: "mauro net train d".into(),
            host: None,
            slurm: None,
            dir: dir.to_path_buf(),
        }
    }

    fn watch_with(points: &[&str]) -> Watch {
        let dir = tempfile::tempdir().unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        // Nobody is asked what the GPUs are doing: a test is the same on a
        // machine with one and a machine without.
        watch.gpu = Probe::fixed(Default::default());
        watch.points = points.iter().filter_map(|l| LossPoint::parse(l)).collect();
        watch
    }

    /// Every row `watch` draws on a terminal `width` by `height`.
    fn rows(watch: &mut Watch, width: u16, height: u16) -> Vec<String> {
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| watch.draw(frame)).unwrap();
        let buffer = terminal.backend().buffer();
        buffer
            .content
            .chunks(width as usize)
            .map(|row| row.iter().map(|c| c.symbol()).collect())
            .collect()
    }

    #[test]
    fn the_parameters_are_listed_and_scroll_where_they_do_not_fit() {
        let dir = tempfile::tempdir().unwrap();
        let args: Vec<String> = ["net", "train", "d", "--batch-size", "16"]
            .map(str::to_string)
            .to_vec();
        let parameters = crate::defaults::parameters(&args).unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        watch.parameters = Some(parameters.clone());

        let shown = rows(&mut watch, 110, 30).join("\n");
        assert!(shown.contains("Parameters"), "{shown}");
        assert!(shown.contains("<dataset>"), "{shown}");
        assert!(shown.contains("--batch-size"), "{shown}");
        // Thirty options do not fit in thirty rows less the rest: scrolled to
        // the end, the last is in sight and the first is not.
        let last = &parameters.last().unwrap().name;
        assert!(!shown.contains(last.as_str()), "{last} is out of sight");
        watch.handle(KeyEvent::from(KeyCode::End));
        let shown = rows(&mut watch, 110, 30).join("\n");
        assert!(shown.contains(last.as_str()), "{shown}");
        assert!(!shown.contains("<dataset>"), "{shown}");
        assert!(watch.parameters_scroll < parameters.len(), "clamped");
        watch.handle(KeyEvent::from(KeyCode::Home));
        assert_eq!(watch.parameters_scroll, 0);

        // A job started before they were recorded says so.
        watch.parameters = None;
        let shown = rows(&mut watch, 110, 30).join("\n");
        assert!(shown.contains("Not recorded"), "{shown}");
    }

    #[test]
    fn it_draws_a_running_job_and_asks_it_to_pause_and_stop() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let dir = tempfile::tempdir().unwrap();
        let status = Status {
            state: State::Running,
            epoch: 2,
            epochs: 4,
            done: 50,
            of: 100,
            iteration: 120,
            train_loss: Some(0.5),
            ..Status::default()
        };
        std::fs::write(dir.path().join("status"), status.to_text()).unwrap();
        std::fs::write(
            dir.path().join(LOSSES_FILE),
            "t 1 1 1.0\nt 1 2 0.9\nv 1 2 0.95\nt 2 3 0.8\nt 2",
        )
        .unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        // The half line at the end is waited for, not misread.
        assert_eq!(watch.points.len(), 4);

        let mut terminal = Terminal::new(TestBackend::new(110, 30)).unwrap();
        terminal.draw(|frame| watch.draw(frame)).unwrap();
        let buffer = terminal.backend().buffer();
        let shown: String = buffer.content.iter().map(|c| c.symbol()).collect();
        for wanted in [
            "Commands",
            "Loss",
            "Epoch 2/4",
            "iteration 120",
            "Whole run",
            "pause",
        ] {
            assert!(shown.contains(wanted), "{wanted} missing");
        }

        watch.handle(KeyEvent::from(KeyCode::Char('p')));
        assert_eq!(Control::read(dir.path()), Control::Pause);
        // One press asks, a second confirms.
        watch.handle(KeyEvent::from(KeyCode::Char('s')));
        assert_eq!(Control::read(dir.path()), Control::Pause);
        watch.handle(KeyEvent::from(KeyCode::Char('s')));
        assert_eq!(Control::read(dir.path()), Control::Stop);
        assert!(matches!(
            watch.handle(KeyEvent::from(KeyCode::Esc)),
            Action::Back
        ));
    }

    #[test]
    fn a_server_shows_its_address_and_output_and_cannot_be_paused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("output.log"),
            "Serving 3 runs of trainings on http://0.0.0.0:8765/\n  open http://box:8765/ from \
             another machine\nimported map.omap\n",
        )
        .unwrap();
        let status = Status {
            state: State::Running,
            ..Status::default()
        };
        status.write(dir.path()).unwrap();
        std::fs::write(
            dir.path().join(crate::net_web::QUEUE_FILE),
            "4\trunning\t0.4500\treading the tiles\t12.0\ta.omap\tUNet_1\t12\t10.0.0.2\n\
             5\tqueued\t0.0000\twaiting\t3.0\tb.omap\tUNet_1\t12\t10.0.0.3\n\
             3\tdone\t1.0000\tdone\t17.0\tc.omap\tUNet_2\t12\t10.0.0.2\n",
        )
        .unwrap();
        let mut job = job_in(dir.path());
        job.kind = crate::jobs::SERVER.into();
        job.command = "mauro net web --port 8765".into();
        let mut watch = Watch::new(job);
        watch.gpu = Probe::fixed(Default::default());

        let shown = rows(&mut watch, 120, 24).join("\n");
        for wanted in [
            "open http://box:8765/",
            "imported map.omap",
            "stop the server",
            "Queue · 1 waiting",
            "#4 a.omap",
            "reading the tiles 45%",
            "#5 b.omap · UNet_1 · waiting, 1 ahead",
            "#3 c.omap · UNet_2 · read in 17 s",
        ] {
            assert!(shown.contains(wanted), "{wanted} missing from\n{shown}");
        }
        for unwanted in ["Loss", "Whole run", "pause"] {
            assert!(!shown.contains(unwanted), "{unwanted} in\n{shown}");
        }
        watch.handle(KeyEvent::from(KeyCode::Char('p')));
        assert_eq!(Control::read(dir.path()), Control::Run, "nothing to pause");
        watch.handle(KeyEvent::from(KeyCode::Char('s')));
        watch.handle(KeyEvent::from(KeyCode::Char('s')));
        assert_eq!(Control::read(dir.path()), Control::Stop);
    }

    /// A running job's screen, drawn against `snapshot`, as text.
    fn shown_with(pid: Option<u32>, snapshot: crate::tui::gpu::Snapshot) -> String {
        shown_on(pid, None, snapshot)
    }

    /// The same, for a job which says it runs on `host`.
    fn shown_on(
        pid: Option<u32>,
        host: Option<&str>,
        snapshot: crate::tui::gpu::Snapshot,
    ) -> String {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let dir = tempfile::tempdir().unwrap();
        let status = Status {
            state: State::Running,
            epoch: 1,
            epochs: 2,
            pid,
            host: host.map(str::to_string),
            ..Status::default()
        };
        std::fs::write(dir.path().join("status"), status.to_text()).unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(snapshot);
        let mut terminal = Terminal::new(TestBackend::new(120, 34)).unwrap();
        terminal.draw(|frame| watch.draw(frame)).unwrap();
        let buffer = terminal.backend().buffer();
        buffer.content.iter().map(|c| c.symbol()).collect()
    }

    fn two_gpus() -> crate::tui::gpu::Snapshot {
        use crate::tui::gpu::{parse_apps, parse_gpus, Snapshot};
        Snapshot {
            available: true,
            gpus: parse_gpus(
                "0, GPU-a, NVIDIA GeForce GTX 1650, 4, 4096, 0, 36, 6.38, 85.00, 300\n\
                 1, GPU-b, NVIDIA GeForce RTX 4060 Ti, 8190, 16380, 87, 54, 120.5, 165.00, 2310\n",
            ),
            apps: parse_apps("GPU-b, 4242, 7900\n"),
        }
    }

    #[test]
    fn the_gpu_a_job_holds_is_drawn_with_its_memory_and_the_other_is_not() {
        let shown = shown_with(Some(4242), two_gpus());
        for wanted in [
            "GPU 1",
            "RTX 4060 Ti",
            "load 87%",
            "54 °C",
            "120/165 W",
            "2310 MHz",
            "8190 / 16380 MiB",
            "this job 7900 MiB",
        ] {
            assert!(shown.contains(wanted), "{wanted} missing from:\n{shown}");
        }
        assert!(!shown.contains("GTX 1650"), "{shown}");
    }

    #[test]
    fn a_job_on_another_machine_is_not_looked_up_on_this_ones_gpus() {
        // The pid is one this machine's driver lists: it is not the job's.
        let shown = shown_on(Some(4242), Some("no-such-node.invalid"), two_gpus());
        assert!(shown.contains("runs on no-such-node.invalid"), "{shown}");
        assert!(!shown.contains("RTX 4060 Ti"), "{shown}");
        // On this one, it is.
        let here = maur_o::net::monitor::hostname();
        let shown = shown_on(Some(4242), here.as_deref(), two_gpus());
        assert!(shown.contains("RTX 4060 Ti"), "{shown}");
    }

    #[test]
    fn a_job_the_driver_does_not_list_says_so_and_no_driver_says_nothing() {
        let shown = shown_with(Some(7), two_gpus());
        assert!(shown.contains("holds no memory on any GPU"), "{shown}");
        assert!(!shown.contains("RTX 4060 Ti"), "{shown}");

        let shown = shown_with(Some(4242), Default::default());
        assert!(!shown.contains("GPU"), "{shown}");
        // A job which never said what its process is has nothing to look up.
        let shown = shown_with(None, two_gpus());
        assert!(!shown.contains("MiB"), "{shown}");
    }

    #[test]
    fn the_series_has_a_validation_point_and_an_end_per_epoch() {
        let watch = watch_with(&[
            "t 1 1 1.0",
            "t 1 2 0.9",
            "v 1 2 0.95",
            "t 2 3 0.8",
            "t 2 4 0.7",
            "v 2 4 0.75",
            "t 3 5 0.6",
        ]);
        let series = watch.series(&watch.points, 100);
        assert_eq!(series.train.len(), 5);
        assert_eq!(series.valid, [(2.0, 0.95), (4.0, 0.75)]);
        assert_eq!(series.epoch_ends, [3.0, 5.0]);
    }

    #[test]
    fn a_long_run_is_averaged_into_the_buckets() {
        let lines: Vec<String> = (1..=1000).map(|i| format!("t 1 {i} 1.0")).collect();
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let watch = watch_with(&refs);
        assert!(watch.series(&watch.points, 100).train.len() <= 100);
    }

    /// Tab goes through the charts the run has numbers for and no others: a
    /// run without a lines layer never offers the line IoU.
    #[test]
    fn tab_goes_through_what_the_run_has_numbers_for() {
        let dir = tempfile::tempdir().unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        assert_eq!(watch.views(), [View::Loss]);
        watch.handle(KeyEvent::from(KeyCode::Tab));
        assert_eq!(watch.view, View::Loss, "nothing else to show");

        std::fs::write(dir.path().join(ACCURACY_FILE), "t 1 1 50.0\n").unwrap();
        std::fs::write(dir.path().join(LINE_IOU_FILE), "t 1 1 2.5\nv 1 1 3.5\n").unwrap();
        watch.tick();
        assert_eq!(watch.views(), [View::Loss, View::Accuracy, View::LineIou]);

        for expected in [View::Accuracy, View::LineIou, View::Loss] {
            watch.handle(KeyEvent::from(KeyCode::Tab));
            assert_eq!(watch.view, expected);
        }

        // A run with a scale head has its error to chart as well.
        std::fs::write(
            dir.path().join(SCALE_ERROR_FILE),
            "t 1 1 12.0
",
        )
        .unwrap();
        watch.tick();
        assert_eq!(
            watch.views(),
            [View::Loss, View::Accuracy, View::LineIou, View::ScaleError]
        );
    }

    /// The latest line IoU of the run is written in the panel beside the loss.
    #[test]
    fn the_panel_says_how_much_of_the_lines_the_run_has_found() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LINE_IOU_FILE), "t 1 1 2.5\nv 1 1 3.5\n").unwrap();
        let status = Status {
            state: State::Running,
            epoch: 1,
            epochs: 4,
            ..Status::default()
        };
        std::fs::write(dir.path().join("status"), status.to_text()).unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        watch.tick();

        let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
        terminal.draw(|frame| watch.draw(frame)).unwrap();
        let text: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(
            text.contains("line IoU: train 2.50% · valid 3.50%"),
            "{text}"
        );
    }

    /// A photo run charts its mean IoU, and its IoU by class with a line
    /// per class: each validation's steps weighted by the class's pixels.
    #[test]
    fn a_photo_run_charts_its_mean_iou_and_every_class() {
        let dir = tempfile::tempdir().unwrap();
        let status = Status {
            state: State::Running,
            epoch: 2,
            epochs: 4,
            ..Status::default()
        };
        std::fs::write(dir.path().join("status"), status.to_text()).unwrap();
        std::fs::write(dir.path().join(MEAN_IOU_FILE), "t 1 1 20.0\nv 1 2 30.0\n").unwrap();
        std::fs::write(
            dir.path().join(CLASS_IOU_FILE),
            "t 1 1 10.0 50 open land\n\
             v 1 2 40.0 100 open land\n\
             v 1 2 10.0 300 open land\n\
             v 1 2 60.0 10 water\n\
             v 2 4 50.0 10 open land\n",
        )
        .unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        assert_eq!(
            watch.views(),
            [View::Loss, View::MeanIou, View::ClassIou],
            "no accuracy written, so none offered"
        );
        assert_eq!(
            watch.class_series(),
            [
                ("open land".to_string(), vec![(2.0, 17.5), (4.0, 50.0)]),
                ("water".to_string(), vec![(2.0, 60.0)]),
            ]
        );

        watch.view = View::ClassIou;
        let text = rows(&mut watch, 140, 40).join("\n");
        assert!(text.contains("IoU by class"), "{text}");
        assert!(
            text.contains("open land") && text.contains("water"),
            "{text}"
        );
        assert!(
            text.contains("mean IoU: train 20.00% · valid 30.00%"),
            "{text}"
        );
        // The panel's line is wrapped where it is too long for it.
        assert!(text.contains("IoU by class (valid):"), "{text}");
        assert!(text.contains("open land 50.0%"), "{text}");
        assert!(text.contains("water 60.0%"), "{text}");
    }

    /// Before its first validation a photo run has no IoU by class to draw,
    /// and says so.
    #[test]
    fn the_iou_by_class_waits_for_a_validation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(CLASS_IOU_FILE), "t 1 1 10.0 50 water\n").unwrap();
        let mut watch = Watch::new(job_in(dir.path()));
        watch.gpu = Probe::fixed(Default::default());
        assert!(watch.views().contains(&View::ClassIou));
        watch.view = View::ClassIou;
        let text = rows(&mut watch, 140, 40).join("\n");
        assert!(text.contains("No IoU by class yet"), "{text}");
    }
}
