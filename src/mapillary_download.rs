//! Downloading street-level photos from Mapillary: the HTTP that
//! [`mapillary`](crate::mapillary) leaves out, for `mauro street` and for
//! any other program that wants the photos (CluMaIn's datasets). Native
//! builds only, like `ureq`.
//!
//! A [`Client`] holds the access token, a client token from
//! <https://www.mapillary.com/dashboard/developers>, sent in the
//! `Authorization` header and never in a URL. [`Client::search`] finds every
//! photo of an area: the boxes [`query_boxes`] cuts it into, each asked again
//! in quarters while its answer is full. [`Client::download`] downloads
//! photos into a folder each, several at once, and [`Client::fetch`] downloads
//! one. Each picture is rectified by [`rectify`](crate::rectify) and written
//! before its record ([`METADATA_FILE`]), so a folder with a record is a
//! finished one and is skipped the next time. A folder an earlier version
//! left unrectified is rectified from the picture it has, without
//! downloading it again.
//!
//! Where Mapillary asks to slow down (its error code 4, or HTTP 429) the
//! client waits, longer each time, and asks again; where a request or the
//! server fails it asks again a few times. A refused token is
//! [`Error::Refused`] at once.
//!
//! What happens on the way is told to a [`Listener`]: the boxes searched,
//! the photos done, the waits. Its [`cancelled`](Listener::cancelled) is
//! asked before every request and during every wait, so a job that is
//! cancelled stops within a request. `()` is a listener that hears nothing
//! and never cancels.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::mapillary::{
    api_error, is_full, metadata, parse_search, quarter, query_boxes, search_url,
    too_small_to_quarter, view_file, ApiError, Image, ImageSize, Picture, Rectification,
    METADATA_FILE, ORIGINAL_FILE, PICTURE_FILE, SEARCH_LIMIT,
};
use crate::osm::BBox;
use crate::rectify::{fit_view, panorama_views, render, Camera, Model};

/// How many photos [`Client::download`] downloads at once.
pub const WORKERS: usize = 4;

/// How many times a request to the API is made before giving up.
pub const ATTEMPTS: usize = 5;

/// How many times a picture is asked for before giving up.
pub const PICTURE_ATTEMPTS: usize = 3;

/// How long to wait before asking again after a failure.
pub const RETRY_DELAY: Duration = Duration::from_secs(2);

/// How long to wait first when Mapillary asks to slow down; doubled each time.
pub const RATE_DELAY: Duration = Duration::from_secs(15);

/// The largest answer read: far more than a search's or an original photo.
pub const MAX_RESPONSE: u64 = 128 << 20;

/// How long a request may take in all, with a [`Client::new`] agent.
pub const TIMEOUT: Duration = Duration::from_secs(300);

/// How often a wait asks its listener whether it is cancelled.
const CANCEL_CHECK: Duration = Duration::from_millis(200);

/// How the photos are rectified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rectify {
    /// How many level views a panorama is made into, at headings evenly
    /// round from north.
    pub views: usize,
    /// How wide a panorama's views are, in degrees.
    pub fov: f64,
    /// How far above the horizon a panorama's views look, in degrees
    /// (negative, below it).
    pub pitch: f64,
    /// Whether the picture as downloaded is kept too ([`ORIGINAL_FILE`]).
    pub keep_original: bool,
}

/// Why a search or a download stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Mapillary could not be reached, or answered with something else.
    /// What is not downloaded is downloaded by asking again.
    Unreachable(String),
    /// Mapillary refused the access token: what it said.
    Refused(String),
    /// A picture or a record could not be written.
    Write(String),
    /// The listener said to stop.
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unreachable(why) | Error::Write(why) => f.write_str(why),
            Error::Refused(said) => write!(f, "Mapillary refused the access token: {said}"),
            Error::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// How one photo's download went, where it went well.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// Downloaded and written, rectified or not.
    Downloaded(Rectification),
    /// There already from a version that did not rectify, and rectified now.
    Upgraded(Rectification),
    /// There already, finished.
    Already,
    /// Mapillary gave no picture of it to download.
    NoPicture,
}

/// Why one photo's download failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// The picture could not be had: the other photos go on.
    Download(String),
    /// It could not be written: [`Client::download`] stops.
    Write(String),
    /// The listener said to stop.
    Cancelled,
}

/// What a [`Listener`] is told.
#[derive(Debug)]
pub enum Event<'a> {
    /// The area is searched in so many boxes.
    Searching {
        /// How many.
        boxes: usize,
    },
    /// One more of those boxes searched, with the quarters it was asked
    /// again in.
    Searched {
        /// How many photos have been found so far.
        found: usize,
    },
    /// A box is asked again in quarters, after this error.
    Quartered {
        /// What Mapillary answered.
        error: &'a ApiError,
    },
    /// More than [`SEARCH_LIMIT`] photos within a few metres of a point:
    /// only that many of them are taken.
    Crowded {
        /// The point's longitude.
        lon: f64,
        /// Its latitude.
        lat: f64,
    },
    /// Mapillary asked to slow down: nothing is asked for so long.
    SlowDown {
        /// How long.
        wait: Duration,
    },
    /// So many photos are downloaded.
    Downloading {
        /// How many.
        photos: usize,
    },
    /// One photo is done, however it went.
    Fetched {
        /// The photo.
        image: &'a Image,
        /// How it went.
        outcome: &'a Result<Outcome, Problem>,
    },
}

/// Who is told what a search or a download does, and says whether to stop.
/// Called from several threads at once during [`Client::download`].
pub trait Listener: Sync {
    /// Whether to stop: asked before every request and during every wait.
    fn cancelled(&self) -> bool {
        false
    }

    /// Something happened.
    fn event(&self, event: Event<'_>) {
        let _ = event;
    }
}

/// Hears nothing, never cancels.
impl Listener for () {}

/// What [`Client::download`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Photos downloaded now.
    pub downloaded: usize,
    /// Photos an earlier version left unrectified, rectified now.
    pub upgraded: usize,
    /// Photos already there, finished.
    pub already: usize,
    /// Photos Mapillary gave no picture of.
    pub no_picture: usize,
    /// Photos kept as downloaded, by id, and why.
    pub not_rectified: Vec<(String, String)>,
    /// Photos that could not be downloaded, by id, and why.
    pub failed: Vec<(String, String)>,
}

/// Mapillary's API, and the token to ask it with.
pub struct Client {
    agent: ureq::Agent,
    token: String,
}

impl Client {
    /// A client asking with `token`, through an agent of its own (a
    /// [`TIMEOUT`] in all, `maur-o/<version>` as its user agent).
    pub fn new(token: impl Into<String>) -> Client {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(TIMEOUT))
            .user_agent(concat!("maur-o/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Client::with_agent(agent, token)
    }

    /// A client asking with `token` through `agent`. Its HTTP statuses are
    /// read whatever its `http_status_as_error` says.
    pub fn with_agent(agent: ureq::Agent, token: impl Into<String>) -> Client {
        Client {
            agent,
            token: token.into(),
        }
    }

    /// Every photo Mapillary has in `area`, by id, with the URL of its
    /// picture at `size`. Nothing is filtered: [`Filter`](crate::mapillary::Filter),
    /// [`thin`](crate::mapillary::thin) and [`spread`](crate::mapillary::spread)
    /// do it on what this gives.
    pub fn search(
        &self,
        area: &BBox,
        size: ImageSize,
        listener: &dyn Listener,
    ) -> Result<Vec<Image>, Error> {
        let boxes = query_boxes(area);
        listener.event(Event::Searching { boxes: boxes.len() });
        let mut found = BTreeMap::new();
        for b in &boxes {
            self.search_box(b, size, &mut found, listener)?;
            listener.event(Event::Searched { found: found.len() });
        }
        Ok(found.into_values().collect())
    }

    /// Adds every photo in `b` to `found`, asking again in quarters where
    /// the answer is full, or an error a smaller box may not get.
    fn search_box(
        &self,
        b: &BBox,
        size: ImageSize,
        found: &mut BTreeMap<String, Image>,
        listener: &dyn Listener,
    ) -> Result<(), Error> {
        let url = search_url(b, SEARCH_LIMIT, size);
        let images = match self.get(&url, listener)? {
            Ok(body) => {
                parse_search(&body, size).map_err(|e| Error::Unreachable(format!("{url}: {e}")))?
            }
            Err(error) if !too_small_to_quarter(b) => {
                listener.event(Event::Quartered { error: &error });
                for q in quarter(b) {
                    self.search_box(&q, size, found, listener)?;
                }
                return Ok(());
            }
            Err(error) => return Err(Error::Unreachable(format!("Mapillary answered: {error}"))),
        };
        let count = images.len();
        for image in images {
            found.insert(image.id.clone(), image);
        }
        if is_full(count, SEARCH_LIMIT) {
            if too_small_to_quarter(b) {
                let (lon, lat) = b.center();
                listener.event(Event::Crowded { lon, lat });
            } else {
                for q in quarter(b) {
                    self.search_box(&q, size, found, listener)?;
                }
            }
        }
        Ok(())
    }

    /// GETs `url` with the token: its body, or the error Mapillary answered
    /// with. Waits and asks again where it asks to slow down, or where the
    /// request or the server fails.
    fn get(&self, url: &str, listener: &dyn Listener) -> Result<Result<String, ApiError>, Error> {
        let mut rate_delay = RATE_DELAY;
        let mut last = Error::Unreachable(format!("{url}: no answer"));
        for _ in 0..ATTEMPTS {
            if listener.cancelled() {
                return Err(Error::Cancelled);
            }
            let response = self
                .agent
                .get(url)
                .config()
                .http_status_as_error(false)
                .build()
                .header("Authorization", &format!("OAuth {}", self.token))
                .call();
            let mut response = match response {
                Ok(response) => response,
                Err(e) => {
                    last = Error::Unreachable(format!("cannot reach Mapillary: {e}"));
                    wait(RETRY_DELAY, listener)?;
                    continue;
                }
            };
            let status = response.status().as_u16();
            let body = match response
                .body_mut()
                .with_config()
                .limit(MAX_RESPONSE)
                .read_to_string()
            {
                Ok(body) => body,
                Err(e) => {
                    last = Error::Unreachable(format!("{url}: {e}"));
                    wait(RETRY_DELAY, listener)?;
                    continue;
                }
            };
            let error = api_error(&body);
            if status == 429 || error.as_ref().is_some_and(ApiError::is_rate_limit) {
                listener.event(Event::SlowDown { wait: rate_delay });
                wait(rate_delay, listener)?;
                rate_delay *= 2;
                last = Error::Unreachable(
                    "Mapillary kept asking to slow down: try again later".into(),
                );
                continue;
            }
            if status == 401 || status == 403 || error.as_ref().is_some_and(ApiError::is_token) {
                return Err(Error::Refused(
                    error.map_or(format!("HTTP {status}"), |e| e.to_string()),
                ));
            }
            if status >= 500 {
                last = Error::Unreachable(format!("Mapillary answered HTTP {status}"));
                wait(RETRY_DELAY, listener)?;
                continue;
            }
            if let Some(error) = error {
                return Ok(Err(error));
            }
            if !(200..300).contains(&status) {
                return Err(Error::Unreachable(format!(
                    "Mapillary answered HTTP {status}"
                )));
            }
            return Ok(Ok(body));
        }
        Err(last)
    }

    /// Downloads every photo of `images` not already in `out` into its
    /// folder (`out/<id>/`, as [`fetch`](Self::fetch) does it), [`WORKERS`]
    /// at once. A photo that cannot be downloaded is reported and the rest
    /// go on; one that cannot be written stops it all.
    pub fn download(
        &self,
        images: &[Image],
        out: &Path,
        rectify: Rectify,
        listener: &dyn Listener,
    ) -> Result<Report, Error> {
        listener.event(Event::Downloading {
            photos: images.len(),
        });
        let next = AtomicUsize::new(0);
        let report = Mutex::new(Report::default());
        let fatal: Mutex<Option<Error>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                scope.spawn(|| loop {
                    if fatal.lock().expect("no worker panics").is_some() {
                        return;
                    }
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(image) = images.get(at) else { return };
                    let outcome = self.fetch(image, &out.join(&image.id), rectify, listener);
                    {
                        let mut report = report.lock().expect("no worker panics");
                        match &outcome {
                            Ok(Outcome::Downloaded(rectification)) => {
                                report.downloaded += 1;
                                if let Rectification::Not(why) = rectification {
                                    report.not_rectified.push((image.id.clone(), why.clone()));
                                }
                            }
                            Ok(Outcome::Upgraded(rectification)) => {
                                report.upgraded += 1;
                                if let Rectification::Not(why) = rectification {
                                    report.not_rectified.push((image.id.clone(), why.clone()));
                                }
                            }
                            Ok(Outcome::Already) => report.already += 1,
                            Ok(Outcome::NoPicture) => report.no_picture += 1,
                            Err(Problem::Download(why)) => {
                                report.failed.push((image.id.clone(), why.clone()))
                            }
                            Err(Problem::Write(why)) => {
                                *fatal.lock().expect("no worker panics") =
                                    Some(Error::Write(why.clone()));
                            }
                            Err(Problem::Cancelled) => {
                                *fatal.lock().expect("no worker panics") = Some(Error::Cancelled);
                            }
                        }
                    }
                    listener.event(Event::Fetched {
                        image,
                        outcome: &outcome,
                    });
                });
            }
        });
        if let Some(error) = fatal.into_inner().expect("no worker panics") {
            return Err(error);
        }
        let mut report = report.into_inner().expect("no worker panics");
        report.failed.sort();
        report.not_rectified.sort();
        Ok(report)
    }

    /// Downloads one photo into `folder` and rectifies it: its pictures
    /// first, then its record, so that a folder with a record is a finished
    /// one ([`is_finished`]), which is left as it is. A folder an earlier
    /// version left unrectified is rectified from the picture it has,
    /// without downloading it again.
    pub fn fetch(
        &self,
        image: &Image,
        folder: &Path,
        rectify: Rectify,
        listener: &dyn Listener,
    ) -> Result<Outcome, Problem> {
        let record = folder.join(METADATA_FILE);
        let earlier = record.is_file();
        if earlier && is_rectified(&record) {
            return Ok(Outcome::Already);
        }
        let local = if earlier {
            std::fs::read(folder.join(PICTURE_FILE)).ok()
        } else {
            None
        };
        let upgraded = local.is_some();
        let bytes = match local {
            Some(bytes) => bytes,
            None => {
                // The picture's URL is signed by itself: the token is not sent with it.
                let Some(url) = &image.picture_url else {
                    return Ok(Outcome::NoPicture);
                };
                let mut last = String::new();
                let mut picture = None;
                for _ in 0..PICTURE_ATTEMPTS {
                    if listener.cancelled() {
                        return Err(Problem::Cancelled);
                    }
                    match self.picture(url) {
                        Ok(bytes) => {
                            picture = Some(bytes);
                            break;
                        }
                        Err(why) => {
                            last = why;
                            wait(RETRY_DELAY, listener).map_err(|_| Problem::Cancelled)?;
                        }
                    }
                }
                picture.ok_or(Problem::Download(last))?
            }
        };
        std::fs::create_dir_all(folder)
            .map_err(|e| Problem::Write(format!("cannot make {}: {e}", folder.display())))?;
        let (pictures, rectification) = rectify_into(folder, image, &bytes, rectify)?;
        let text = serde_json::to_string_pretty(&metadata(image, &pictures, &rectification))
            .expect("a JSON value is always written");
        write_atomically(&record, text.as_bytes()).map_err(Problem::Write)?;
        Ok(if upgraded {
            Outcome::Upgraded(rectification)
        } else {
            Outcome::Downloaded(rectification)
        })
    }

    /// GETs a picture: its bytes, where it is a JPEG.
    fn picture(&self, url: &str) -> Result<Vec<u8>, String> {
        let mut response = self
            .agent
            .get(url)
            .config()
            .http_status_as_error(false)
            .build()
            .call()
            .map_err(|e| e.to_string())?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(format!("HTTP {status}"));
        }
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let body = response
            .body_mut()
            .with_config()
            .limit(MAX_RESPONSE)
            .read_to_vec()
            .map_err(|e| e.to_string())?;
        if !content_type.starts_with("image/") && !body.starts_with(&[0xFF, 0xD8]) {
            return Err(format!("answered with {content_type} instead of a picture"));
        }
        Ok(body)
    }
}

/// Waits `time`, asking `listener` along the way whether to stop.
fn wait(time: Duration, listener: &dyn Listener) -> Result<(), Error> {
    let end = Instant::now() + time;
    loop {
        if listener.cancelled() {
            return Err(Error::Cancelled);
        }
        let now = Instant::now();
        if now >= end {
            return Ok(());
        }
        std::thread::sleep(CANCEL_CHECK.min(end - now));
    }
}

/// Whether `folder` holds a photo downloaded and rectified: its record is
/// there, written after its pictures, and says how it was rectified.
pub fn is_finished(folder: &Path) -> bool {
    is_rectified(&folder.join(METADATA_FILE))
}

/// Whether the record at `path` is of a rectified folder: one written
/// before rectification has no `rectified`.
fn is_rectified(path: &Path) -> bool {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|record| record.get("rectified").is_some())
}

/// Writes a photo's pictures into `folder` from `bytes`, its picture as
/// downloaded: a panorama's level views (`foto-<heading>.jpg`, the picture
/// as downloaded removed), a photo's level, undistorted view (`foto.jpg`),
/// or, where it cannot be rectified, the picture as it is (`foto.jpg`).
fn rectify_into(
    folder: &Path,
    image: &Image,
    bytes: &[u8],
    rectify: Rectify,
) -> Result<(Vec<Picture>, Rectification), Problem> {
    let write = |name: &str, content: &[u8]| {
        write_atomically(&folder.join(name), content).map_err(Problem::Write)
    };
    let decoded = match image::load_from_memory(bytes) {
        Ok(decoded) => decoded.to_rgb8(),
        Err(e) => return Err(Problem::Download(format!("not a picture: {e}"))),
    };
    let (width, height) = decoded.dimensions();
    if rectify.keep_original {
        write(ORIGINAL_FILE, bytes)?;
    }
    let as_downloaded = |why: String| -> Result<(Vec<Picture>, Rectification), Problem> {
        write(PICTURE_FILE, bytes)?;
        Ok((
            vec![Picture {
                file: PICTURE_FILE.into(),
                width,
                height,
                view: None,
            }],
            Rectification::Not(why),
        ))
    };
    let camera = match Camera::of(image) {
        Ok(camera) => camera,
        Err(why) => return as_downloaded(why),
    };
    let views = if camera.model == Model::Spherical {
        panorama_views(
            &camera,
            width,
            height,
            rectify.views,
            rectify.fov,
            rectify.pitch,
        )
    } else {
        match fit_view(&camera, width, height) {
            Some(view) => vec![view],
            None => {
                return as_downloaded(
                    "it looks too far up or down for a level view to fit in it".into(),
                )
            }
        }
    };
    let mut pictures = Vec::with_capacity(views.len());
    for view in views {
        let file = if camera.model == Model::Spherical {
            view_file(view.heading)
        } else {
            PICTURE_FILE.to_string()
        };
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 92)
            .encode_image(&render(&decoded, &camera, &view))
            .map_err(|e| Problem::Write(format!("cannot encode {file}: {e}")))?;
        write(&file, &jpeg)?;
        pictures.push(Picture {
            file,
            width: view.width,
            height: view.height,
            view: Some(view),
        });
    }
    if camera.model == Model::Spherical {
        // The equirectangular picture an earlier version left, now in views.
        std::fs::remove_file(folder.join(PICTURE_FILE)).ok();
    }
    Ok((
        pictures,
        Rectification::Done {
            model: camera.model,
            levelled: camera.levelled,
        },
    ))
}

/// Writes `path` all at once: to a temporary file beside it, then renamed
/// over it, so a failure halfway never leaves half a file. The error says
/// which file could not be written.
pub fn write_atomically(path: &Path, content: &[u8]) -> Result<(), String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.street.tmp"));
    std::fs::write(&temporary, content)
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|e| {
            std::fs::remove_file(&temporary).ok();
            format!("cannot write {}: {e}", path.display())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANSWER: &str = include_str!("../tests/data/mapillary_images.json");

    const RECTIFY: Rectify = Rectify {
        views: 4,
        fov: 90.0,
        pitch: 0.0,
        keep_original: false,
    };

    /// Says to stop from the start.
    struct Stop;

    impl Listener for Stop {
        fn cancelled(&self) -> bool {
            true
        }
    }

    fn images() -> Vec<Image> {
        parse_search(ANSWER, ImageSize::Px2048).unwrap()
    }

    fn area() -> BBox {
        BBox {
            min_lon: 11.0,
            min_lat: 44.0,
            max_lon: 11.01,
            max_lat: 44.01,
        }
    }

    #[test]
    fn a_cancelled_search_asks_nothing() {
        // The token is no token, and no server is asked: it stops first.
        let client = Client::new("none");
        let result = client.search(&area(), ImageSize::Px256, &Stop);
        assert_eq!(result, Err(Error::Cancelled));
    }

    #[test]
    fn a_cancelled_download_downloads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let client = Client::new("none");
        let images = images();
        let result = client.download(&images, dir.path(), RECTIFY, &Stop);
        assert_eq!(result, Err(Error::Cancelled));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_finished_folder_is_left_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let image = &images()[0];
        let folder = dir.path().join(&image.id);
        std::fs::create_dir_all(&folder).unwrap();
        let record = r#"{"id": "x", "rectified": {"done": true}}"#;
        std::fs::write(folder.join(METADATA_FILE), record).unwrap();
        assert!(is_finished(&folder));
        // Never downloaded, never cancelled: there already.
        let outcome = Client::new("none").fetch(image, &folder, RECTIFY, &Stop);
        assert_eq!(outcome, Ok(Outcome::Already));
        assert_eq!(
            std::fs::read_to_string(folder.join(METADATA_FILE)).unwrap(),
            record
        );
    }

    #[test]
    fn a_folder_without_its_record_is_not_finished() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_finished(dir.path()));
        std::fs::write(dir.path().join(METADATA_FILE), r#"{"id": "x"}"#).unwrap();
        assert!(!is_finished(dir.path()), "written before rectification");
    }

    #[test]
    fn an_unrectified_folder_is_rectified_from_its_picture() {
        let dir = tempfile::tempdir().unwrap();
        // A photo whose camera says too little to rectify it: it is kept as
        // it is, from the folder, never downloaded.
        let mut image = images()[0].clone();
        image.fields.remove("camera_type");
        image.fields.remove("camera_parameters");
        image.fields.remove("computed_rotation");
        image.picture_url = None;
        let folder = dir.path().join(&image.id);
        std::fs::create_dir_all(&folder).unwrap();
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode_image(&image::RgbImage::new(8, 6))
            .unwrap();
        std::fs::write(folder.join(PICTURE_FILE), &jpeg).unwrap();
        std::fs::write(folder.join(METADATA_FILE), r#"{"id": "x"}"#).unwrap();
        let outcome = Client::new("none")
            .fetch(&image, &folder, RECTIFY, &())
            .unwrap();
        assert!(matches!(outcome, Outcome::Upgraded(_)), "{outcome:?}");
        assert!(is_finished(&folder));
    }

    #[test]
    fn writing_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.json");
        write_atomically(&path, b"{}").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        let missing = dir.path().join("no").join("b.json");
        assert!(write_atomically(&missing, b"{}")
            .unwrap_err()
            .starts_with("cannot write"));
    }
}
