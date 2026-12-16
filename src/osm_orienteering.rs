//! What OpenStreetMap features look like on an orienteering map: the symbol
//! set of a mapping standard — ISSprOM 2019-2 for sprint, ISOM 2017-2 for the
//! forest — and the tag rules deciding which feature gets which symbol.
//!
//! # The symbol set is the standard's own
//!
//! Nothing here defines a symbol. Each standard's symbol set is a reference
//! map shipped in `maps/` (`ISOM_10k.omap`, Mapper's own set; `ISSprOM_4k.omap`,
//! Mapper's ISSprOM 2019 brought to 2019-2 by `maps/tools/issprom_2019_2.py`),
//! and its colours and symbols go into the written map as that file
//! spells them ([`crate::xml_reader::read_fragments_str`]): every symbol of
//! the standard, the ones no feature was drawn with too, as a map Mapper
//! starts from one of its sets has them. The map is at the set's own scale,
//! 1:4000 and 1:10000, the only scale its symbols are drawn for.
//!
//! # The rules
//!
//! A feature gets a symbol by its *code*, the standard's number for it
//! (`"521"` is a building in both), so a rule reads like the standard
//! does. Each rule has an id too, what it takes a feature for (`"building"`,
//! `"road.minor"`, `"street"`), the same in both standards: [`OSM_RULES`]
//! lists them, and [`OrienteeringStyle::area_rule`],
//! [`OrienteeringStyle::line_rule`] and [`OrienteeringStyle::strip_rule`] say
//! which a feature is drawn by, for a tool that treats features by what they
//! are. They start from the cross-reference tables Mapper ships for
//! OpenStreetMap (`OSM-ISSprOM 2019.crt`, `OSM-ISOM 2017-2.crt`), and depart
//! from them where a sprint map wants more: paved squares and parkings,
//! roads by how much traffic they carry, stairways, canopies.
//!
//! OpenStreetMap does not say how fast one runs through a wood or over a
//! fence, which is what an orienteering map is mostly about. A wood is
//! runnable forest unless tagged dense or young; a wall or a fence is
//! impassable unless a `height` under 1.5 m says otherwise, as Mapper's
//! tables have them. The map is a base for the mapper's field work, not
//! a finished map.
//!
//! Land settled or closed to the public — residential, commercial,
//! industrial land, allotments, cemeteries, farmyards, private gardens —
//! is an area that shall not be entered, as in Mapper's tables. What lies
//! on it — a park, a square, a pond — is cut out of it (see
//! [`crate::osm_convert::convert`]): every area symbol here but the
//! buildings, the canopies and the marshes is
//! [ground](crate::osm_convert::OsmRules::ground).
//!
//! Buildings wall to wall are joined into one block, with no outline
//! between them, and so are those mapped less than half a meter apart.
//!
//! Nothing underground is drawn: tunnels, culverts, and whatever is on a
//! negative `layer`. Of the trees, only those tagged a landmark or a natural
//! monument: a city maps every tree in its streets and parks. There are no
//! names: an orienteering map has none.
//!
//! On a sprint map a paved street is a paved area as wide as the street,
//! pavements included, laid around its centre line: its `width` or
//! `lanes` where it has them, what is usual for its kind where not (see
//! [`street_width`]); the streets of the map joined into one area. A path
//! is a footprint of fixed width. On a forest map roads are ISOM's lines.
//!
//! A park is open land with scattered trees, and its lawns, where mapped
//! on their own, open land. A portico — a walkway `covered=arcade` or `colonnade`,
//! as Bologna maps its own — is a canopy 4 m wide, cut out of the building
//! it runs under.

use std::collections::{HashMap, HashSet};

use crate::osm::Tags;
use crate::osm_convert::{OsmRules, Strip};
use crate::osm_style::{surface, Surface};
use crate::xml_reader::{read_fragments_str, Fragments};

/// The ISSprOM 2019-2 symbol set, at 1:4000.
pub(crate) const ISSPROM: &str = include_str!("../maps/ISSprOM_4k.omap");
/// The ISOM 2017-2 symbol set, at 1:10000.
pub(crate) const ISOM: &str = include_str!("../maps/ISOM_10k.omap");

/// A mapping standard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standard {
    /// ISSprOM 2019-2, for sprint orienteering, at 1:4000.
    Issprom,
    /// ISOM 2017-2, for forest orienteering, at 1:10000.
    Isom,
}

impl Standard {
    /// The standard's name, as the reference maps give it.
    pub fn name(self) -> &'static str {
        match self {
            Standard::Issprom => "ISSprOM 2019-2",
            Standard::Isom => "ISOM 2017-2",
        }
    }

    /// The reference map holding the standard's symbol set.
    pub(crate) fn reference(self) -> &'static str {
        match self {
            Standard::Issprom => ISSPROM,
            Standard::Isom => ISOM,
        }
    }
}

/// A standard's symbol set, and the rules for drawing OpenStreetMap with it.
pub struct OrienteeringStyle {
    /// The standard.
    pub standard: Standard,
    /// Its colours and symbols, as the reference map spells them.
    pub fragments: Fragments,
    scale: i32,
    /// The id of each symbol, by code.
    ids: HashMap<String, i32>,
    /// The symbols which are land cover.
    ground: HashSet<i32>,
    /// The building symbol.
    building: i32,
}

/// The value of attribute `name` in the first tag of `element`.
fn attribute<'a>(element: &'a str, name: &str) -> Option<&'a str> {
    let tag = &element[..element.find('>')?];
    let key = format!(" {name}=\"");
    let start = tag.find(&key)? + key.len();
    let end = start + tag[start..].find('"')?;
    Some(&tag[start..end])
}

/// A rule of [`OSM_RULES`], by its id: `"building"`, `"road.minor"`.
pub type RuleId = &'static str;

/// What a rule draws a feature as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleKind {
    /// An area, of a closed way or a multipolygon
    /// ([`OrienteeringStyle::area_rule`]).
    Area,
    /// A line, of a way ([`OrienteeringStyle::line_rule`]).
    Line,
    /// An area's symbol as wide as the feature along a way: a street, a
    /// portico ([`OrienteeringStyle::strip_rule`]).
    Strip,
}

/// One of the rules OpenStreetMap features are drawn by: what a feature is
/// taken for, whatever symbol a standard then draws it with. For a tool that
/// wants to treat features by what they are (a dataset's classes) the way
/// this module draws them.
#[derive(Clone, Copy, Debug)]
pub struct RuleInfo {
    /// What a feature is taken for, the same in both standards.
    pub id: RuleId,
    /// What it draws the feature as.
    pub kind: RuleKind,
    /// What it is, in a few words, with the tags it takes.
    pub label: &'static str,
    /// The tags of a feature it is the rule of (see
    /// [`OrienteeringStyle::rule_code`]).
    pub example: &'static [(&'static str, &'static str)],
}

const fn rule(
    id: RuleId,
    kind: RuleKind,
    label: &'static str,
    example: &'static [(&'static str, &'static str)],
) -> RuleInfo {
    RuleInfo {
        id,
        kind,
        label,
        example,
    }
}

/// Every rule features are drawn by, in the order they are tried in (of
/// each kind): every id [`OrienteeringStyle::area_rule`],
/// [`OrienteeringStyle::line_rule`] and [`OrienteeringStyle::strip_rule`]
/// give is one of these, and each example is taken by its own rule (the
/// tests try both).
pub const OSM_RULES: &[RuleInfo] = {
    use RuleKind::{Area, Line, Strip};
    &[
        rule("building", Area, "Building (building=*)", &[("building", "yes")]),
        rule(
            "building.roof",
            Area,
            "Roof, carport (building=roof|carport)",
            &[("building", "roof")],
        ),
        rule("canopy", Area, "Canopy (man_made=canopy)", &[("man_made", "canopy")]),
        rule(
            "water",
            Area,
            "Water (natural=water, riverbank, reservoir, basin, swimming pool)",
            &[("natural", "water")],
        ),
        rule(
            "water.intermittent",
            Area,
            "Water, intermittent (intermittent=yes)",
            &[("natural", "water"), ("intermittent", "yes")],
        ),
        rule("wetland", Area, "Marsh (natural=wetland)", &[("natural", "wetland")]),
        rule(
            "paved.street_area",
            Area,
            "Street or pedestrian area (highway=* area, area:highway=*)",
            &[("highway", "pedestrian"), ("area", "yes")],
        ),
        rule(
            "paved.parking",
            Area,
            "Parking, in the open (amenity=parking)",
            &[("amenity", "parking")],
        ),
        rule(
            "paved.platform",
            Area,
            "Platform (railway=platform, public_transport=platform)",
            &[("railway", "platform")],
        ),
        rule("paved.square", Area, "Square (place=square)", &[("place", "square")]),
        rule(
            "pitch.paved",
            Area,
            "Pitch or track, paved (leisure=pitch|track, surface paved)",
            &[("leisure", "pitch"), ("surface", "asphalt")],
        ),
        rule(
            "pitch",
            Area,
            "Pitch or track (leisure=pitch|track)",
            &[("leisure", "pitch")],
        ),
        rule(
            "closed.residential",
            Area,
            "Residential land (landuse=residential)",
            &[("landuse", "residential")],
        ),
        rule(
            "closed.commercial",
            Area,
            "Commercial land (landuse=commercial|retail)",
            &[("landuse", "commercial")],
        ),
        rule(
            "closed.industrial",
            Area,
            "Industrial land (landuse=industrial, garages, military, railway, construction, landfill)",
            &[("landuse", "industrial")],
        ),
        rule(
            "closed.agricultural",
            Area,
            "Allotments, farmyard (landuse=allotments|farmyard)",
            &[("landuse", "farmyard")],
        ),
        rule(
            "closed.cemetery",
            Area,
            "Cemetery (landuse=cemetery, amenity=grave_yard)",
            &[("landuse", "cemetery")],
        ),
        rule("closed.prison", Area, "Prison (amenity=prison)", &[("amenity", "prison")]),
        rule(
            "closed.private_garden",
            Area,
            "Private garden (leisure=garden, access=private|no)",
            &[("leisure", "garden"), ("access", "private")],
        ),
        rule(
            "wood.sparse",
            Area,
            "Wood, sparse (wood:density=sparse)",
            &[("natural", "wood"), ("wood:density", "sparse")],
        ),
        rule(
            "wood.dense",
            Area,
            "Wood, dense (wood:density=dense)",
            &[("natural", "wood"), ("wood:density", "dense")],
        ),
        rule(
            "wood.young",
            Area,
            "Wood, young (wood:age=young)",
            &[("natural", "wood"), ("wood:age", "young")],
        ),
        rule(
            "wood",
            Area,
            "Wood, forest (natural=wood, landuse=forest)",
            &[("natural", "wood")],
        ),
        rule("scrub", Area, "Scrub (natural=scrub)", &[("natural", "scrub")]),
        rule(
            "heath",
            Area,
            "Heath, grassland (natural=heath|grassland)",
            &[("natural", "heath")],
        ),
        rule("park", Area, "Park (leisure=park)", &[("leisure", "park")]),
        rule(
            "grass",
            Area,
            "Grass, meadow (landuse=grass, meadow, village_green, recreation_ground)",
            &[("landuse", "grass")],
        ),
        rule(
            "open.leisure",
            Area,
            "Garden, playground, golf course, common, dog park (leisure=*)",
            &[("leisure", "playground")],
        ),
        rule("farmland", Area, "Farmland (landuse=farmland)", &[("landuse", "farmland")]),
        rule("orchard", Area, "Orchard (landuse=orchard)", &[("landuse", "orchard")]),
        rule("vineyard", Area, "Vineyard (landuse=vineyard)", &[("landuse", "vineyard")]),
        rule("sand", Area, "Sand, beach, dune (natural=sand|beach|dune)", &[("natural", "sand")]),
        rule("bare_rock", Area, "Bare rock (natural=bare_rock)", &[("natural", "bare_rock")]),
        rule("scree", Area, "Scree, shingle (natural=scree|shingle)", &[("natural", "scree")]),
        rule(
            "portico",
            Strip,
            "Portico, 4 m wide (covered=arcade|colonnade)",
            &[("highway", "footway"), ("covered", "arcade")],
        ),
        rule(
            "street.major",
            Strip,
            "Main street, as wide as it is (highway=motorway…secondary, paved; ISSprOM)",
            &[("highway", "primary")],
        ),
        rule(
            "street",
            Strip,
            "Street, as wide as it is (highway=tertiary…service, paved; ISSprOM)",
            &[("highway", "residential")],
        ),
        rule(
            "road.major",
            Line,
            "Main road (highway=motorway, trunk, primary, secondary)",
            &[("highway", "primary")],
        ),
        rule(
            "road.major_link",
            Line,
            "Main road's link (highway=*_link)",
            &[("highway", "primary_link")],
        ),
        rule(
            "road.tertiary",
            Line,
            "Tertiary road (highway=tertiary)",
            &[("highway", "tertiary")],
        ),
        rule(
            "road.tertiary_link",
            Line,
            "Tertiary road's link (highway=tertiary_link)",
            &[("highway", "tertiary_link")],
        ),
        rule(
            "road.minor",
            Line,
            "Minor road (highway=residential, unclassified, living_street, pedestrian)",
            &[("highway", "residential")],
        ),
        rule(
            "road.minor.unpaved",
            Line,
            "Minor road, unpaved",
            &[("highway", "residential"), ("surface", "gravel")],
        ),
        rule(
            "service",
            Line,
            "Service road (highway=service)",
            &[("highway", "service")],
        ),
        rule(
            "service.minor",
            Line,
            "Driveway, parking aisle, alley (service=*)",
            &[("highway", "service"), ("service", "driveway")],
        ),
        rule(
            "service.unpaved",
            Line,
            "Service road, unpaved",
            &[("highway", "service"), ("surface", "gravel")],
        ),
        rule(
            "track.paved",
            Line,
            "Track, paved (tracktype=grade1)",
            &[("highway", "track"), ("tracktype", "grade1")],
        ),
        rule(
            "track.rough",
            Line,
            "Track, rough (tracktype=grade4|grade5)",
            &[("highway", "track"), ("tracktype", "grade5")],
        ),
        rule("track", Line, "Track (highway=track)", &[("highway", "track")]),
        rule(
            "footway",
            Line,
            "Footway, cycleway (highway=footway|cycleway)",
            &[("highway", "footway")],
        ),
        rule(
            "footway.unpaved",
            Line,
            "Footway, cycleway, unpaved",
            &[("highway", "footway"), ("surface", "gravel")],
        ),
        rule("bridleway", Line, "Bridleway (highway=bridleway)", &[("highway", "bridleway")]),
        rule(
            "path.faint",
            Line,
            "Path, faint (trail_visibility, smoothness)",
            &[("highway", "path"), ("trail_visibility", "bad")],
        ),
        rule(
            "path.paved",
            Line,
            "Path, paved",
            &[("highway", "path"), ("surface", "asphalt")],
        ),
        rule("path", Line, "Path (highway=path)", &[("highway", "path")]),
        rule("steps", Line, "Stairway (highway=steps)", &[("highway", "steps")]),
        rule("railway", Line, "Railway (railway=rail, subway…)", &[("railway", "rail")]),
        rule("tram", Line, "Tramway (railway=tram; ISSprOM)", &[("railway", "tram")]),
        rule("river", Line, "River, canal (waterway=river|canal)", &[("waterway", "river")]),
        rule("stream", Line, "Stream (waterway=stream)", &[("waterway", "stream")]),
        rule(
            "waterway.intermittent",
            Line,
            "Ditch, drain, intermittent stream",
            &[("waterway", "ditch")],
        ),
        rule(
            "wall.low",
            Line,
            "Wall, low (height under 1.5 m)",
            &[("barrier", "wall"), ("height", "1")],
        ),
        rule("wall", Line, "Wall (barrier=wall|city_wall)", &[("barrier", "wall")]),
        rule(
            "retaining_wall",
            Line,
            "Retaining wall (barrier=retaining_wall)",
            &[("barrier", "retaining_wall")],
        ),
        rule(
            "fence.low",
            Line,
            "Fence, low (height under 1.5 m)",
            &[("barrier", "fence"), ("height", "1")],
        ),
        rule("fence", Line, "Fence (barrier=fence|wire_fence)", &[("barrier", "fence")]),
        rule(
            "railing",
            Line,
            "Railing, guard rail (barrier=railing|guard_rail)",
            &[("barrier", "railing")],
        ),
        rule("hedge", Line, "Hedge (barrier=hedge)", &[("barrier", "hedge")]),
        rule("ditch", Line, "Ditch (barrier=ditch)", &[("barrier", "ditch")]),
        rule("power.line", Line, "Power line (power=line)", &[("power", "line")]),
        rule(
            "power.minor_line",
            Line,
            "Minor power line (power=minor_line)",
            &[("power", "minor_line")],
        ),
        rule("aerialway", Line, "Aerialway (aerialway=*)", &[("aerialway", "chair_lift")]),
        rule("cliff", Line, "Cliff (natural=cliff)", &[("natural", "cliff")]),
        rule(
            "pipeline.overhead",
            Line,
            "Pipeline, overhead",
            &[("man_made", "pipeline"), ("location", "overhead")],
        ),
        rule(
            "pipeline.overground",
            Line,
            "Pipeline, on the ground",
            &[("man_made", "pipeline"), ("location", "overground")],
        ),
        rule("cutline", Line, "Cutline (man_made=cutline)", &[("man_made", "cutline")]),
    ]
};

/// The codes of the area symbols which are not land cover: drawn over it,
/// rather than cutting it.
const OVER_GROUND: &[&str] = &[
    "308", "308.1", "310", "521", "521.2", "521.3", "522", "522.1", "522.3",
];

impl OrienteeringStyle {
    /// The symbol set of `standard`.
    pub fn new(standard: Standard) -> OrienteeringStyle {
        let text = standard.reference();
        let fragments = read_fragments_str(text).expect("the shipped symbol sets are well-formed");
        let scale = text
            .find("<georeferencing ")
            .and_then(|at| attribute(&text[at..], "scale"))
            .and_then(|s| s.parse().ok())
            .expect("the shipped symbol sets have a scale");
        let mut ids = HashMap::new();
        let mut ground = HashSet::new();
        for fragment in &fragments.symbols {
            let Some(code) = attribute(&fragment.text, "code") else {
                continue;
            };
            // The first symbol with a code is the standard's; a later one
            // with the same code is a helper.
            ids.entry(code.to_string()).or_insert(fragment.id);
            let area = matches!(attribute(&fragment.text, "type"), Some("4" | "16"));
            if area && !OVER_GROUND.contains(&code) {
                ground.insert(fragment.id);
            }
        }
        let building = ids["521"];
        OrienteeringStyle {
            standard,
            fragments,
            scale,
            ids,
            ground,
            building,
        }
    }

    /// The id of the symbol with this code.
    ///
    /// Panics where the standard has none: every code is one of the rules'
    /// own, and the tests try them all.
    pub fn id(&self, code: &str) -> i32 {
        *self
            .ids
            .get(code)
            .unwrap_or_else(|| panic!("no symbol {code} in {}", self.standard.name()))
    }

    /// The code of the symbol with this id.
    pub fn code(&self, id: i32) -> Option<&str> {
        self.ids
            .iter()
            .find(|(_, &i)| i == id)
            .map(|(code, _)| code.as_str())
    }

    /// `sprint` for ISSprOM, `forest` for ISOM.
    fn pick(&self, sprint: &'static str, forest: &'static str) -> &'static str {
        match self.standard {
            Standard::Issprom => sprint,
            Standard::Isom => forest,
        }
    }

    fn ids(&self, codes: Vec<&'static str>) -> Vec<i32> {
        codes.into_iter().map(|code| self.id(code)).collect()
    }

    /// The codes of the area symbols a closed way or a multipolygon is
    /// drawn with. See [`OsmRules::area_symbols`].
    pub fn area_codes(&self, tags: &Tags, multipolygon: bool) -> Vec<&'static str> {
        self.area_rule(tags, multipolygon)
            .map(|(_, code)| code)
            .into_iter()
            .collect()
    }

    /// The rule of [`OSM_RULES`] a closed way or a multipolygon is drawn by,
    /// and the code of its area symbol.
    pub fn area_rule(&self, tags: &Tags, multipolygon: bool) -> Option<(RuleId, &'static str)> {
        if underground(tags) {
            return None;
        }
        let get = |key: &str| tags.get(key).unwrap_or("");
        let private = matches!(get("access"), "private" | "no");

        // Buildings and roofs.
        match get("building") {
            "" | "no" => {}
            "roof" | "carport" => return Some(("building.roof", "522")),
            "ruins" => return None,
            _ => return Some(("building", "521")),
        }
        if tags.is("man_made", "canopy") {
            return Some(("canopy", "522"));
        }

        // Water.
        let water = tags.is("natural", "water")
            || tags.is("waterway", "riverbank")
            || matches!(get("landuse"), "reservoir" | "basin")
            || tags.is("leisure", "swimming_pool");
        if water {
            return Some(if tags.is("intermittent", "yes") {
                ("water.intermittent", "302")
            } else {
                ("water", "301")
            });
        }
        if tags.is("natural", "wetland") {
            return Some(("wetland", "308"));
        }

        // Paved ground: squares, pedestrian areas, parkings, platforms.
        let paved = self.pick("501.5", "501.1");
        let highway_area = tags.get("highway").is_some()
            && (multipolygon || tags.is("area", "yes"))
            || tags.get("area:highway").is_some();
        if highway_area {
            return Some(("paved.street_area", paved));
        }
        let parking = tags.is("amenity", "parking")
            && !matches!(get("parking"), "underground" | "multi-storey" | "rooftop");
        if parking {
            return Some(("paved.parking", paved));
        }
        if tags.is("railway", "platform") || tags.is("public_transport", "platform") {
            return Some(("paved.platform", paved));
        }
        if tags.is("place", "square") {
            return Some(("paved.square", paved));
        }
        if matches!(get("leisure"), "pitch" | "track") {
            return Some(if surface(tags) == Surface::Paved {
                ("pitch.paved", paved)
            } else {
                ("pitch", "401")
            });
        }

        // Land closed to runners.
        let closed = match get("landuse") {
            "residential" => Some("closed.residential"),
            "commercial" | "retail" => Some("closed.commercial"),
            "industrial" | "garages" | "military" | "railway" | "construction" | "landfill" => {
                Some("closed.industrial")
            }
            "allotments" | "farmyard" => Some("closed.agricultural"),
            "cemetery" => Some("closed.cemetery"),
            _ => None,
        }
        .or_else(|| match get("amenity") {
            "prison" => Some("closed.prison"),
            "grave_yard" => Some("closed.cemetery"),
            _ => None,
        })
        .or_else(|| (tags.is("leisure", "garden") && private).then_some("closed.private_garden"));
        if let Some(rule) = closed {
            return Some((rule, "520"));
        }

        // Vegetation.
        let wood = matches!(get("landuse"), "forest") || tags.is("natural", "wood");
        if wood {
            let young = matches!(get("wood:age"), "young" | "very_young");
            return Some(match get("wood:density") {
                "sparse" => ("wood.sparse", "404"),
                "dense" => ("wood.dense", "408"),
                _ if young => ("wood.young", "408"),
                _ => ("wood", "405"),
            });
        }
        if tags.is("natural", "scrub") {
            return Some(("scrub", "408"));
        }
        if matches!(get("natural"), "heath" | "grassland") {
            return Some(("heath", "403"));
        }
        // A park is lawns and trees: open land with scattered trees, its
        // lawns, where mapped on their own, open land lying on it.
        if tags.is("leisure", "park") {
            return Some(("park", "402"));
        }
        if matches!(
            get("landuse"),
            "grass" | "meadow" | "village_green" | "recreation_ground"
        ) {
            return Some(("grass", "401"));
        }
        if matches!(
            get("leisure"),
            "garden" | "playground" | "golf_course" | "common" | "dog_park"
        ) {
            return Some(("open.leisure", "401"));
        }
        match get("landuse") {
            "farmland" => return Some(("farmland", "412")),
            "orchard" => return Some(("orchard", "413")),
            "vineyard" => return Some(("vineyard", "414")),
            _ => {}
        }

        // Bare ground.
        match get("natural") {
            "sand" | "beach" | "dune" => Some(("sand", "213")),
            "bare_rock" => Some(("bare_rock", "214")),
            "scree" | "shingle" => Some(("scree", "210")),
            _ => None,
        }
    }

    /// The codes of the line symbols a way is drawn with. See
    /// [`OsmRules::line_symbols`].
    pub fn line_codes(&self, tags: &Tags) -> Vec<&'static str> {
        self.line_rule(tags)
            .map(|(_, code)| code)
            .into_iter()
            .collect()
    }

    /// The rule of [`OSM_RULES`] a way is drawn by as a line, and the code of
    /// its line symbol.
    pub fn line_rule(&self, tags: &Tags) -> Option<(RuleId, &'static str)> {
        if underground(tags) {
            return None;
        }
        let get = |key: &str| tags.get(key).unwrap_or("");
        if let Some(highway) = tags.get("highway") {
            if tags.is("area", "yes") || self.strip_rule(tags).is_some() {
                return None;
            }
            self.road(highway, tags)
        } else if let Some(railway) = tags.get("railway") {
            match railway {
                "rail" | "light_rail" | "narrow_gauge" | "subway" | "preserved" | "monorail"
                | "funicular" => Some(("railway", self.pick("509.1", "509"))),
                "tram" => match self.standard {
                    Standard::Issprom => Some(("tram", "509.2")),
                    // A tram runs in the street: at forest scales the
                    // street is all there is to draw.
                    Standard::Isom => None,
                },
                _ => None,
            }
        } else if let Some(waterway) = tags.get("waterway") {
            let intermittent = tags.is("intermittent", "yes");
            match waterway {
                "river" | "canal" if !intermittent => Some(("river", self.pick("305", "304"))),
                "stream" if !intermittent => Some(("stream", "305")),
                "river" | "canal" | "stream" | "ditch" | "drain" => {
                    Some(("waterway.intermittent", "306"))
                }
                _ => None,
            }
        } else if let Some(barrier) = tags.get("barrier") {
            let low = height(tags).is_some_and(|h| h < 1.5);
            match barrier {
                "wall" | "city_wall" if low => Some(("wall.low", "513.1")),
                "wall" | "city_wall" => Some(("wall", "515")),
                "retaining_wall" => Some(("retaining_wall", "513.2")),
                "fence" | "wire_fence" | "railing" if low => Some(("fence.low", "516")),
                "fence" | "wire_fence" => Some(("fence", "518")),
                "railing" | "guard_rail" => Some(("railing", "516")),
                "hedge" if tags.is("area", "yes") => None,
                "hedge" => Some(("hedge", self.pick("411.1", "410.4"))),
                "ditch" => Some(("ditch", "306")),
                _ => None,
            }
        } else if let Some(power) = tags.get("power") {
            match power {
                "line" => Some(("power.line", self.pick("511", "511.1"))),
                "minor_line" => Some(("power.minor_line", "510")),
                _ => None,
            }
        } else if tags.get("aerialway").is_some() {
            match get("aerialway") {
                "no" | "station" | "pylon" | "goods" => None,
                _ => Some(("aerialway", "510")),
            }
        } else if tags.is("natural", "cliff") {
            Some(("cliff", "201"))
        } else {
            match (get("man_made"), get("location")) {
                ("pipeline", "overhead") => Some(("pipeline.overhead", "528")),
                ("pipeline", "overground") => Some(("pipeline.overground", "529")),
                ("cutline", _) => Some(("cutline", "508")),
                _ => None,
            }
        }
    }

    /// The code and width of the strip a way is drawn as (see
    /// [`OsmRules::strip`]), and whether it cuts what it runs under.
    ///
    /// A portico (a way `covered=arcade` or `colonnade`, as Bologna's are
    /// mapped: the walkway under the building) is a canopy 4 m wide, cut out
    /// of the building. On a sprint map a paved street is a paved area as wide
    /// as the street, pavements included ([`street_width`]), rather than a
    /// footprint of fixed width, so that the ground between it and the
    /// houses is not left to whatever area the street runs through — most
    /// often land not to be entered.
    pub fn strip_code(&self, tags: &Tags) -> Option<(&'static str, f64, bool)> {
        self.strip_rule(tags)
            .map(|(_, code, width, cuts)| (code, width, cuts))
    }

    /// [`Self::strip_code`], with the rule of [`OSM_RULES`] it is drawn by
    /// first.
    pub fn strip_rule(&self, tags: &Tags) -> Option<(RuleId, &'static str, f64, bool)> {
        let highway = tags.get("highway")?;
        if underground(tags) || tags.is("area", "yes") {
            return None;
        }
        if matches!(tags.get("covered"), Some("arcade" | "colonnade")) && highway != "steps" {
            return Some(("portico", "522", PORTICO_WIDTH, true));
        }
        if self.standard != Standard::Issprom || surface(tags) == Surface::Unpaved {
            return None;
        }
        let heavy = matches!(
            highway,
            "motorway"
                | "trunk"
                | "primary"
                | "secondary"
                | "motorway_link"
                | "trunk_link"
                | "primary_link"
                | "secondary_link"
        );
        let width = street_width(highway, tags)?;
        Some(if heavy {
            ("street.major", "501.11", width, false)
        } else {
            ("street", "501.5", width, false)
        })
    }

    /// The rule and the code of a road, a path or a stairway.
    fn road(&self, highway: &str, tags: &Tags) -> Option<(RuleId, &'static str)> {
        let get = |key: &str| tags.get(key).unwrap_or("");
        let paved = surface(tags);
        let sprint = self.standard == Standard::Issprom;
        let rule = match highway {
            "motorway" | "trunk" | "primary" | "secondary" => {
                ("road.major", self.pick("501.19", "502"))
            }
            "motorway_link" | "trunk_link" | "primary_link" | "secondary_link" => {
                ("road.major_link", self.pick("501.18", "502"))
            }
            "tertiary" => ("road.tertiary", self.pick("501.9", "503")),
            "tertiary_link" => ("road.tertiary_link", self.pick("501.8", "503")),
            "unclassified" | "residential" | "living_street" | "road" | "pedestrian" => match paved
            {
                Surface::Unpaved => ("road.minor.unpaved", self.pick("505.2", "504")),
                _ => ("road.minor", self.pick("501.8", "503")),
            },
            "service" => match (paved, get("service")) {
                (Surface::Unpaved, _) => ("service.unpaved", self.pick("505.2", "504")),
                (_, "parking_aisle" | "driveway" | "alley") => {
                    ("service.minor", self.pick("501.7", "503"))
                }
                _ => ("service", self.pick("501.8", "503")),
            },
            "track" => match (get("tracktype"), paved) {
                ("grade1", _) | (_, Surface::Paved) => ("track.paved", self.pick("501.7", "503")),
                ("grade4" | "grade5", _) => ("track.rough", "505"),
                _ => ("track", self.pick("505.2", "504")),
            },
            // A crossing is drawn by the street it crosses.
            "footway" if tags.is("footway", "crossing") => return None,
            "footway" | "cycleway" => match paved {
                Surface::Unpaved => ("footway.unpaved", "505"),
                _ => ("footway", self.pick("501.6", "505")),
            },
            "bridleway" => ("bridleway", self.pick("506", "505")),
            "path" => {
                let faint = matches!(
                    get("trail_visibility"),
                    "bad" | "horrible" | "no" | "intermediate"
                ) || matches!(get("smoothness"), "horrible" | "very_horrible");
                match paved {
                    _ if faint => ("path.faint", "507"),
                    Surface::Paved if sprint => ("path.paved", "501.6"),
                    Surface::Paved => ("path.paved", "505"),
                    _ => ("path", "506"),
                }
            }
            "steps" => ("steps", "532"),
            _ => return None,
        };
        Some(rule)
    }

    /// The code the rule `rule` gives its example in this standard: what a
    /// feature it is taken for is drawn with. `None` where the standard draws
    /// none by it (ISOM has no strips of street, nor trams).
    pub fn rule_code(&self, rule: &RuleInfo) -> Option<&'static str> {
        let tags = Tags(
            rule.example
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        );
        let (id, code) = match rule.kind {
            RuleKind::Area => self.area_rule(&tags, false)?,
            RuleKind::Line => self.line_rule(&tags)?,
            RuleKind::Strip => self.strip_rule(&tags).map(|(id, code, _, _)| (id, code))?,
        };
        (id == rule.id).then_some(code)
    }

    /// The codes of the point symbols a tagged node is drawn with. See
    /// [`OsmRules::point_symbols`].
    pub fn point_codes(&self, tags: &Tags) -> Vec<&'static str> {
        if underground(tags) {
            return Vec::new();
        }
        let get = |key: &str| tags.get(key).unwrap_or("");
        let code = match (get("natural"), get("man_made"), get("amenity")) {
            ("spring", _, _) => Some("312"),
            // A city maps every tree in its streets and parks; the map
            // shows the prominent ones only.
            ("tree", _, _) => match get("denotation") {
                "landmark" | "natural_monument" => Some("417"),
                _ => None,
            },
            ("stone", _, _) => Some("204"),
            // Both standards draw a cave as 203.1, turned to point into it.
            ("cave_entrance", _, _) => Some("203.1"),
            ("knoll", _, _) => Some("109"),
            ("hollow" | "depression", _, _) => Some("111"),
            (_, "water_well", _) | (_, _, "fountain" | "drinking_water") => Some("311"),
            (
                _,
                "tower"
                | "mast"
                | "chimney"
                | "lighthouse"
                | "water_tower"
                | "communications_tower",
                _,
            ) => Some("524"),
            (_, _, "hunting_stand") => Some("525"),
            (_, "cairn" | "survey_point", _) => Some("526"),
            (_, _, "feeding_place") => Some("527"),
            _ => None,
        };
        let code = code.or_else(|| {
            let plaque = matches!(get("memorial"), "plaque" | "blue_plaque" | "stolperstein");
            match get("historic") {
                "memorial" if plaque => return None,
                "memorial" | "boundary_stone" | "wayside_cross" | "wayside_shrine" => {
                    return Some("526")
                }
                _ => {}
            }
            if tags.is("highway", "milestone") {
                return Some("526");
            }
            if tags.is("tourism", "information")
                && matches!(get("information"), "guidepost" | "map" | "board")
            {
                return Some("531");
            }
            match get("building") {
                "" | "no" => None,
                _ => Some("521.1"),
            }
        });
        code.into_iter().collect()
    }
}

/// The widest gap between two buildings that is taken for a mapping
/// inaccuracy and closed, in meters: no passage is this narrow.
const BUILDING_GAP: f64 = 0.5;

/// How wide a portico is, in meters: Bologna's are 3 to 5.
const PORTICO_WIDTH: f64 = 4.0;

/// How wide a pavement is, in meters.
const PAVEMENT_WIDTH: f64 = 1.5;

/// How wide a street is on the ground, in meters, pavements included: its
/// `width` where it has one, else its `lanes` at 3.25 m, else what is usual
/// for its kind; plus a pavement on each side its `sidewalk` tags say, or,
/// where they say nothing, on both sides of a street in town. `None` for a
/// way which is no street.
pub fn street_width(highway: &str, tags: &Tags) -> Option<f64> {
    let get = |key: &str| tags.get(key).unwrap_or("");
    let (usual, in_town) = match highway {
        "motorway" | "trunk" => (7.5, false),
        "primary" => (7.5, true),
        "secondary" => (7.0, true),
        "tertiary" => (6.5, true),
        "motorway_link" | "trunk_link" | "primary_link" | "secondary_link" | "tertiary_link" => {
            (5.0, false)
        }
        "residential" => (6.0, true),
        "unclassified" | "road" => (6.0, false),
        "living_street" => (5.0, false),
        "pedestrian" => (6.0, false),
        "service" => match get("service") {
            "parking_aisle" => (5.0, false),
            "driveway" | "alley" => (3.5, false),
            _ => (4.5, false),
        },
        _ => return None,
    };
    let carriageway = tags
        .get("width")
        .and_then(|w| {
            let w = w.trim();
            w.strip_suffix('m').unwrap_or(w).trim().parse::<f64>().ok()
        })
        .filter(|w| *w > 0.0)
        .or_else(|| {
            tags.get("lanes")
                .and_then(|l| l.parse::<f64>().ok())
                .map(|l| l * 3.25)
        })
        .unwrap_or(usual);
    let side = |value: &str| match value {
        "both" => Some(2.0),
        "left" | "right" | "yes" => Some(1.0),
        "no" | "none" | "separate" => Some(0.0),
        _ => None,
    };
    let either = |key: &str| match get(key) {
        "yes" => Some(1.0),
        "no" | "separate" => Some(0.0),
        _ => None,
    };
    let pavements = side(get("sidewalk"))
        .or_else(|| side(get("sidewalk:both")))
        .or_else(
            || match (either("sidewalk:left"), either("sidewalk:right")) {
                (None, None) => None,
                (l, r) => Some(l.unwrap_or(0.0) + r.unwrap_or(0.0)),
            },
        )
        .unwrap_or(if in_town { 2.0 } else { 0.0 });
    Some(carriageway + pavements * PAVEMENT_WIDTH)
}

/// Whether a feature lies under the ground: a tunnel, a culvert, an
/// underground car park, anything on a negative layer.
fn underground(tags: &Tags) -> bool {
    matches!(tags.get("tunnel"), Some("yes" | "culvert"))
        || tags.is("location", "underground")
        || tags
            .get("layer")
            .and_then(|l| l.trim().parse::<i32>().ok())
            .is_some_and(|l| l < 0)
}

/// A wall's or a fence's `height`, in metres.
fn height(tags: &Tags) -> Option<f64> {
    let text = tags.get("height")?.trim();
    let text = text.strip_suffix('m').unwrap_or(text).trim();
    text.parse().ok()
}

impl OsmRules for OrienteeringStyle {
    fn scale(&self) -> i32 {
        self.scale
    }

    /// None: the paper's own white, which on an orienteering map is
    /// runnable forest.
    fn background(&self) -> Option<i32> {
        None
    }

    fn area_symbols(&self, tags: &Tags, multipolygon: bool) -> Vec<i32> {
        self.ids(self.area_codes(tags, multipolygon))
    }

    fn line_symbols(&self, tags: &Tags) -> Vec<i32> {
        self.ids(self.line_codes(tags))
    }

    fn point_symbols(&self, tags: &Tags) -> Vec<i32> {
        self.ids(self.point_codes(tags))
    }

    fn ground(&self, symbol: i32) -> bool {
        self.ground.contains(&symbol)
    }

    /// Buildings: houses wall to wall are one block, as on a sprint map,
    /// and so are those mapped a hair apart.
    fn merge(&self, symbol: i32) -> Option<f64> {
        (symbol == self.building).then_some(BUILDING_GAP)
    }

    fn strip(&self, tags: &Tags) -> Option<Strip> {
        let (code, width, cuts) = self.strip_code(tags)?;
        Some(Strip {
            symbol: self.id(code),
            width,
            cuts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(pairs: &[(&str, &str)]) -> Tags {
        Tags(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        )
    }

    /// One feature of every kind the rules know, so that every code they
    /// can give is looked up in both standards.
    fn every_feature() -> Vec<Tags> {
        let mut all = Vec::new();
        let mut add = |key: &str, values: &[&str], extra: &[(&str, &str)]| {
            for v in values {
                let mut pairs = vec![(key, *v)];
                pairs.extend_from_slice(extra);
                all.push(tags(&pairs));
            }
        };
        add("building", &["yes", "roof", "ruins"], &[]);
        add(
            "man_made",
            &["canopy", "water_well", "tower", "cairn", "cutline"],
            &[],
        );
        add("man_made", &["pipeline"], &[("location", "overhead")]);
        add("man_made", &["pipeline"], &[("location", "overground")]);
        add(
            "natural",
            &[
                "water",
                "wetland",
                "wood",
                "scrub",
                "heath",
                "sand",
                "bare_rock",
                "scree",
                "cliff",
            ],
            &[],
        );
        add(
            "natural",
            &[
                "spring",
                "tree",
                "stone",
                "cave_entrance",
                "knoll",
                "hollow",
            ],
            &[],
        );
        add("natural", &["tree"], &[("denotation", "landmark")]);
        add("natural", &["water"], &[("intermittent", "yes")]);
        add("natural", &["wood"], &[("wood:density", "sparse")]);
        add("natural", &["wood"], &[("wood:density", "dense")]);
        add(
            "landuse",
            &[
                "residential",
                "forest",
                "grass",
                "farmland",
                "orchard",
                "vineyard",
            ],
            &[],
        );
        add("leisure", &["park", "pitch"], &[]);
        add("leisure", &["pitch"], &[("surface", "asphalt")]);
        add(
            "amenity",
            &["parking", "fountain", "hunting_stand", "feeding_place"],
            &[],
        );
        add("place", &["square"], &[]);
        add("highway", &["pedestrian"], &[("area", "yes")]);
        add(
            "highway",
            &[
                "motorway",
                "primary_link",
                "tertiary",
                "tertiary_link",
                "residential",
                "service",
                "track",
                "footway",
                "cycleway",
                "bridleway",
                "path",
                "steps",
                "milestone",
            ],
            &[],
        );
        add(
            "highway",
            &["residential", "service", "path"],
            &[("surface", "gravel")],
        );
        add("highway", &["service"], &[("service", "driveway")]);
        add("highway", &["footway"], &[("covered", "arcade")]);
        add(
            "highway",
            &["secondary", "pedestrian", "living_street"],
            &[],
        );
        add("highway", &["track"], &[("tracktype", "grade1")]);
        add("highway", &["track"], &[("tracktype", "grade5")]);
        add("highway", &["path"], &[("surface", "asphalt")]);
        add("highway", &["path"], &[("trail_visibility", "bad")]);
        add("railway", &["rail", "tram"], &[]);
        add("waterway", &["river", "stream", "ditch"], &[]);
        add("waterway", &["stream"], &[("intermittent", "yes")]);
        add(
            "barrier",
            &[
                "wall",
                "retaining_wall",
                "fence",
                "railing",
                "hedge",
                "ditch",
            ],
            &[],
        );
        add("barrier", &["wall", "fence"], &[("height", "1 m")]);
        add("power", &["line", "minor_line"], &[]);
        add("aerialway", &["chair_lift"], &[]);
        add("historic", &["memorial"], &[]);
        add("tourism", &["information"], &[("information", "board")]);
        all
    }

    #[test]
    fn every_code_the_rules_give_is_in_both_standards() {
        for standard in [Standard::Issprom, Standard::Isom] {
            let style = OrienteeringStyle::new(standard);
            for tags in every_feature() {
                // `id` panics on a code the standard does not have.
                style.area_symbols(&tags, false);
                style.area_symbols(&tags, true);
                style.line_symbols(&tags);
                style.point_symbols(&tags);
                style.strip(&tags);
            }
        }
    }

    #[test]
    fn every_rule_is_listed_and_takes_its_own_example() {
        let listed =
            |id: RuleId, kind: RuleKind| OSM_RULES.iter().any(|r| r.id == id && r.kind == kind);
        let mut ids = HashSet::new();
        for r in OSM_RULES {
            assert!(ids.insert(r.id), "{} twice", r.id);
        }
        for standard in [Standard::Issprom, Standard::Isom] {
            let style = OrienteeringStyle::new(standard);
            for tags in every_feature() {
                for multipolygon in [false, true] {
                    if let Some((id, _)) = style.area_rule(&tags, multipolygon) {
                        assert!(listed(id, RuleKind::Area), "{id} is not listed");
                    }
                }
                if let Some((id, _)) = style.line_rule(&tags) {
                    assert!(listed(id, RuleKind::Line), "{id} is not listed");
                }
                if let Some((id, ..)) = style.strip_rule(&tags) {
                    assert!(listed(id, RuleKind::Strip), "{id} is not listed");
                }
            }
        }
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        let forest = OrienteeringStyle::new(Standard::Isom);
        for r in OSM_RULES {
            let codes = [sprint.rule_code(r), forest.rule_code(r)];
            assert!(
                codes.iter().any(Option::is_some),
                "{}: its example is another's",
                r.id
            );
            // `id` panics on a code the standard does not have.
            if let Some(code) = codes[0] {
                sprint.id(code);
            }
            if let Some(code) = codes[1] {
                forest.id(code);
            }
        }
        // A paved street is a strip in sprint, a road in the forest.
        let street = OSM_RULES.iter().find(|r| r.id == "road.minor").unwrap();
        assert_eq!(
            (sprint.rule_code(street), forest.rule_code(street)),
            (None, Some("503"))
        );
        let street = OSM_RULES.iter().find(|r| r.id == "street").unwrap();
        assert_eq!(sprint.rule_code(street), Some("501.5"));
    }

    #[test]
    fn the_symbol_sets_are_at_their_own_scales() {
        assert_eq!(OrienteeringStyle::new(Standard::Issprom).scale(), 4000);
        assert_eq!(OrienteeringStyle::new(Standard::Isom).scale(), 10000);
    }

    #[test]
    fn roads_are_paved_footprints_in_sprint_and_lines_in_the_forest() {
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        let forest = OrienteeringStyle::new(Standard::Isom);
        let primary = tags(&[("highway", "primary")]);
        assert_eq!(sprint.strip_code(&primary), Some(("501.11", 10.5, false)));
        assert_eq!(forest.line_codes(&primary), ["502"]);
        let residential = tags(&[("highway", "residential")]);
        assert!(sprint.line_codes(&residential).is_empty());
        assert_eq!(sprint.strip_code(&residential), Some(("501.5", 9.0, false)));
        assert_eq!(forest.line_codes(&residential), ["503"]);
        assert_eq!(forest.strip_code(&residential), None);
        // An unpaved street stays a footprint.
        let gravel = tags(&[("highway", "residential"), ("surface", "gravel")]);
        assert_eq!(sprint.line_codes(&gravel), ["505.2"]);
        // A square is paved ground, not a loop of road.
        let square = tags(&[("highway", "pedestrian"), ("area", "yes")]);
        assert_eq!(sprint.area_codes(&square, false), ["501.5"]);
        assert!(sprint.line_codes(&square).is_empty());
    }

    #[test]
    fn a_street_is_as_wide_as_its_tags_say() {
        let width = |pairs: &[(&str, &str)]| street_width("residential", &tags(pairs)).unwrap();
        assert_eq!(width(&[]), 9.0);
        assert_eq!(width(&[("sidewalk", "separate")]), 6.0);
        assert_eq!(width(&[("sidewalk", "right")]), 7.5);
        assert_eq!(width(&[("width", "4 m"), ("sidewalk", "no")]), 4.0);
        assert_eq!(width(&[("lanes", "2"), ("sidewalk:left", "yes")]), 8.0);
        assert_eq!(street_width("footway", &tags(&[])), None);
    }

    #[test]
    fn a_portico_is_a_canopy_cut_out_of_its_building() {
        for standard in [Standard::Issprom, Standard::Isom] {
            let style = OrienteeringStyle::new(standard);
            let portico = tags(&[("highway", "footway"), ("covered", "arcade")]);
            assert_eq!(style.strip_code(&portico), Some(("522", 4.0, true)));
            assert!(style.line_codes(&portico).is_empty());
        }
    }

    #[test]
    fn a_park_has_scattered_trees_and_its_lawn_is_open_land() {
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        assert_eq!(
            sprint.area_codes(&tags(&[("leisure", "park")]), false),
            ["402"]
        );
        assert_eq!(
            sprint.area_codes(&tags(&[("landuse", "grass")]), false),
            ["401"]
        );
    }

    #[test]
    fn a_wall_is_impassable_unless_it_is_low() {
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        assert_eq!(sprint.line_codes(&tags(&[("barrier", "wall")])), ["515"]);
        let low = tags(&[("barrier", "wall"), ("height", "0.8")]);
        assert_eq!(sprint.line_codes(&low), ["513.1"]);
    }

    #[test]
    fn nothing_underground_is_drawn() {
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        let tunnel = tags(&[("highway", "residential"), ("tunnel", "yes")]);
        assert!(sprint.line_codes(&tunnel).is_empty());
        let parking = tags(&[("building", "yes"), ("layer", "-1")]);
        assert!(sprint.area_codes(&parking, false).is_empty());
    }

    #[test]
    fn land_cover_is_ground_and_buildings_are_not() {
        let sprint = OrienteeringStyle::new(Standard::Issprom);
        assert!(sprint.ground(sprint.id("520")));
        assert!(sprint.ground(sprint.id("401")));
        assert!(sprint.ground(sprint.id("501.5")));
        assert!(!sprint.ground(sprint.id("521")));
        assert!(!sprint.ground(sprint.id("522")));
        // A line is no land cover.
        assert!(!sprint.ground(sprint.id("501.8")));
    }

    /// A point symbol's line that goes round back to where it starts is
    /// flagged closed, in both sets: unflagged it is an open line ending
    /// twice at that corner, with two flat ends and no join, and the corner
    /// is drawn without its tip (Ori to-do #56: ISSprOM's 115 triangle).
    #[test]
    fn every_line_round_a_point_symbol_is_closed() {
        use crate::map::Symbol;
        fn open_rings(symbol: &Symbol, code: &str, out: &mut Vec<String>) {
            let Symbol::Point(point) = symbol else {
                return;
            };
            for element in &point.elements {
                let coords = &element.object.coords;
                let line = matches!(element.symbol, Symbol::Line(_));
                if let (true, [first, _, .., last]) = (line, &coords[..]) {
                    if (first.x, first.y) == (last.x, last.y) && !last.is_close_point() {
                        out.push(code.to_string());
                    }
                }
                open_rings(&element.symbol, code, out);
            }
        }
        for (set, text) in [("ISSprOM", ISSPROM), ("ISOM", ISOM)] {
            let (map, _) = crate::xml_reader::read_xml_map_str(text).unwrap();
            let mut open = Vec::new();
            for symbol in &map.symbols {
                if let Symbol::Point(point) = symbol {
                    open_rings(symbol, &point.code, &mut open);
                }
            }
            assert!(open.is_empty(), "{set}: not closed in {open:?}");
        }
    }
}
