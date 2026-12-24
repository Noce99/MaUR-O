//! Every elevation service [`mauro terrain`](crate::terrain) knows of.
//!
//! Each was checked by hand before going in: a box of a known place fetched
//! in more than one CRS and its elevations looked at, what it sends where it
//! has none seen, and its licence found. None needs a key or an account.
//!
//! The order matters: where two cover the same ground, the first one with
//! elevations of the whole map is used. Finer before coarser, newer surveys
//! before older, a region before its country.
//!
//! Left out on purpose: Emilia-Romagna's river-corridor surveys
//! (`Dtm_APC_*`, `Dtm_cgr_emg_fiumi_202305`), too narrow to hold a map, the
//! national 1 m LiDAR its server also serves (`Dtm1x1PST`), licensed for
//! institutional use only (the same survey is all the 1 m LiDAR there is of
//! Piemonte and Lombardia), and its `Dtm10k_ed2014` WCS, which is a coloured
//! picture of the terrain, not elevations. Lombardia's own LiDAR surveys
//! (along its rivers, its lakes) are CNR IRPI's, not to be downloaded: its
//! 5 m DTM has them where they are, resampled.

use crate::orthophoto::LatLonBox;
use crate::terrain::{Protocol, TerrainService};

/// The region of Emilia-Romagna's ArcGIS server, up to its service names.
macro_rules! rer {
    ($name:literal) => {
        concat!(
            "https://servizigis.regione.emilia-romagna.it/arcgis/rest/services/public/",
            $name,
            "/ImageServer"
        )
    };
}

/// The region of Emilia-Romagna's own terms for its open data.
const RER_LICENCE: &str = "CC BY 4.0";

/// The region of Lombardia's ArcGIS server, up to its service names.
macro_rules! lombardia {
    ($name:literal) => {
        concat!(
            "https://www.cartografia.servizirl.it/arcgis2/rest/services/BaseMap/",
            $name,
            "/ImageServer"
        )
    };
}

/// Kartverket's (the Norwegian mapping authority's) ArcGIS server, up to its
/// service names.
macro_rules! kartverket {
    ($name:literal) => {
        concat!(
            "https://hoydedata.no/arcgis/rest/services/",
            $name,
            "/ImageServer"
        )
    };
}

/// Every service, best first.
pub const TERRAIN_SERVICES: &[TerrainService] = &[
    TerrainService {
        id: "it-er-lidar-2025-26",
        area: "Emilia-Romagna, Italy (LiDAR, survey under way)",
        years: "2025–2026",
        url: rer!("DtmRER2025_26"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 0.5,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 10.10,
            min_lat: 43.73,
            max_lon: 12.23,
            max_lat: 45.04,
        },
        attribution: "DTM RER 2025-26, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    TerrainService {
        id: "it-modena-2024",
        area: "Modena (municipality), Italy (LiDAR)",
        years: "2024",
        url: rer!("Dtm_comune_MO_2024"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 0.5,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 10.76,
            min_lat: 44.54,
            max_lon: 11.04,
            max_lat: 44.76,
        },
        attribution: "DTM Comune di Modena 2024, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    TerrainService {
        id: "it-er-lidar-2023-24",
        area: "Emilia-Romagna, Italy (LiDAR)",
        years: "2023–2024",
        url: rer!("DtmRER2023_24"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 0.5,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 9.29,
            min_lat: 43.81,
            max_lon: 12.84,
            max_lat: 45.15,
        },
        attribution: "DTM RER 2023-24, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    TerrainService {
        id: "it-bologna-2023",
        area: "Bologna (municipality), Italy (LiDAR)",
        years: "2023",
        url: rer!("Dtm_comune_BO_2023"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 0.5,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 11.22,
            min_lat: 44.41,
            max_lon: 11.45,
            max_lat: 44.57,
        },
        attribution: "DTM Comune di Bologna 2023, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    TerrainService {
        id: "it-er-lidar-2022",
        area: "Emilia-Romagna, Italy (LiDAR)",
        years: "2022",
        url: rer!("DtmRER2022"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 0.5,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 10.30,
            min_lat: 43.71,
            max_lon: 12.62,
            max_lat: 44.99,
        },
        attribution: "DTM RER 2022, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    // Norway's national height model (NHM), heights in NN2000: airborne
    // LiDAR of at least 2 points/m² (5 round the towns), but for some
    // 37,000 km² above the tree line matched from aerial photos. Kartverket
    // grids it anew in each of the country's three UTM zones; the south's
    // and Finnmark's come before the whole country's in zone 33, so that a
    // map there (in its own zone, as a rule) gets the model's own pixels,
    // not their nearest neighbours on a turned grid. Lakes and the sea near
    // the coast have a level surface (the sea's about 0); the open sea and
    // Svalbard are no data. Zones 32 and 35 end at the border; zone 33 goes
    // some tens of km into Sweden, Finland and Russia with a 10 m model, its
    // cells repeated at 1 m, and is no data beyond.
    TerrainService {
        id: "no-dtm-1m-utm32",
        area: "Norway, the south up to 65.8° N (LiDAR, UTM 32)",
        years: "since 2010",
        url: kartverket!("NHM_DTM_25832"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 1.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 4.25,
            min_lat: 57.75,
            max_lon: 14.42,
            max_lat: 65.82,
        },
        attribution: "Nasjonal høydemodell DTM 1 m, © Kartverket",
        licence: "CC BY 4.0",
    },
    TerrainService {
        id: "no-dtm-1m-utm35",
        area: "Norway, Finnmark (LiDAR, UTM 35)",
        years: "since 2010",
        url: kartverket!("NHM_DTM_25835"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 1.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 18.92,
            min_lat: 68.55,
            max_lon: 31.77,
            max_lat: 71.40,
        },
        attribution: "Nasjonal høydemodell DTM 1 m, © Kartverket",
        licence: "CC BY 4.0",
    },
    TerrainService {
        id: "no-dtm-1m-utm33",
        area: "Norway, all the mainland (LiDAR, UTM 33)",
        years: "since 2010",
        url: kartverket!("NHM_DTM_25833"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 1.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 3.60,
            min_lat: 57.70,
            max_lon: 32.36,
            max_lat: 71.48,
        },
        attribution: "Nasjonal høydemodell DTM 1 m, © Kartverket",
        licence: "CC BY 4.0",
    },
    TerrainService {
        id: "it-er-dtm-5m",
        area: "Emilia-Romagna, Italy (all of it)",
        years: "before 2017",
        url: rer!("Dtm5x5"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 5.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 9.09,
            min_lat: 43.67,
            max_lon: 12.86,
            max_lat: 45.18,
        },
        attribution: "DTM 5x5, Regione Emilia-Romagna",
        licence: RER_LICENCE,
    },
    // Lombardia's best elevations of 2015 put together: its LiDAR along
    // rivers and lakes, its topographic database's, the older 20 m DTM's
    // where there was nothing else.
    TerrainService {
        id: "it-lombardia-dtm-5m",
        area: "Lombardia, Italy (all of it)",
        years: "2015",
        url: lombardia!("DTM5_RL_img"),
        protocol: Protocol::ArcGisImageServer,
        ground_resolution: 5.0,
        max_tile_size: 2000,
        // Within the server's own box (UTM 32N): a map wholly outside it
        // is refused as an error, not answered with no data.
        coverage: LatLonBox {
            min_lon: 8.50,
            min_lat: 44.68,
            max_lon: 11.43,
            max_lat: 46.63,
        },
        attribution: "DTM 5x5 ed. 2015, Regione Lombardia",
        licence: "CC BY 4.0",
    },
    // A LiDAR survey of the whole region, ±0.30 m (±0.60 m under woods
    // and in towns). Its server is a MapServer whose WCS 2.0.1 takes a box
    // in its own CRS only.
    TerrainService {
        id: "it-piemonte-lidar-5m",
        area: "Piemonte, Italy (LiDAR, all of it)",
        years: "2009–2011",
        url: "https://geomap.reteunitaria.piemonte.it/ws/taims/rp-01/taimsdtmwcs/wcs_ice_2009_2011_dtm",
        protocol: Protocol::Wcs1 { coverage: "DTM" },
        ground_resolution: 5.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 6.62,
            min_lat: 44.05,
            max_lon: 9.22,
            max_lat: 46.47,
        },
        attribution: "Ripresa aerea ICE 2009-2011 - DTM 5, Regione Piemonte",
        licence: "CC BY 4.0",
    },
    TerrainService {
        id: "it-tinitaly",
        area: "Italy (TINITALY 1.1)",
        years: "2023",
        url: "https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs",
        protocol: Protocol::Wcs {
            coverage_id: "TINItaly_1_1__tinitaly_dem",
        },
        ground_resolution: 10.0,
        max_tile_size: 2000,
        coverage: LatLonBox {
            min_lon: 6.5,
            min_lat: 35.4,
            max_lon: 18.6,
            max_lat: 47.1,
        },
        attribution: "Tarquini S. et al. (2023), TINITALY 1.1, INGV, doi:10.13127/tinitaly/1.1",
        licence: "CC BY 4.0",
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<&str> = TERRAIN_SERVICES.iter().map(|s| s.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), TERRAIN_SERVICES.len());
    }

    #[test]
    fn bologna_is_covered_finest_first_and_tinitaly_last() {
        let (lat, lon) = (44.494, 11.343);
        let covering: Vec<&str> = TERRAIN_SERVICES
            .iter()
            .filter(|s| s.covers(lat, lon))
            .map(|s| s.id)
            .collect();
        assert_eq!(covering.first(), Some(&"it-er-lidar-2025-26"));
        assert!(covering.contains(&"it-bologna-2023"));
        assert_eq!(covering.last(), Some(&"it-tinitaly"));
        let resolutions: Vec<f64> = TERRAIN_SERVICES
            .iter()
            .map(|s| s.ground_resolution)
            .collect();
        assert!(resolutions.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn milan_and_turin_are_covered_by_their_regions_first() {
        let first = |lat, lon| {
            TERRAIN_SERVICES
                .iter()
                .find(|s| s.covers(lat, lon))
                .map(|s| s.id)
        };
        assert_eq!(first(45.464, 9.19), Some("it-lombardia-dtm-5m"));
        assert_eq!(first(45.07, 7.69), Some("it-piemonte-lidar-5m"));
    }

    #[test]
    fn norway_is_covered_by_its_zones_first_and_by_the_whole_last() {
        let covering = |lat, lon| -> Vec<&str> {
            TERRAIN_SERVICES
                .iter()
                .filter(|s| s.covers(lat, lon))
                .map(|s| s.id)
                .collect()
        };
        let (south, finnmark, all) = ("no-dtm-1m-utm32", "no-dtm-1m-utm35", "no-dtm-1m-utm33");
        // Trondheim, Oslo, Bergen.
        assert_eq!(covering(63.4181, 10.2605), [south, all]);
        assert_eq!(covering(59.91, 10.75), [south, all]);
        assert_eq!(covering(60.39, 5.32), [south, all]);
        // Bodø, Vadsø.
        assert_eq!(covering(67.28, 14.40), [all]);
        assert_eq!(covering(70.07, 29.75), [finnmark, all]);
        // Svalbard, Copenhagen.
        assert!(covering(78.22, 15.65).is_empty());
        assert!(covering(55.7, 12.5).is_empty());
        assert_eq!(covering(59.33, 18.06), [all]); // a box: the probe finds none
    }

    #[test]
    fn only_tinitaly_covers_rome() {
        let covering: Vec<&str> = TERRAIN_SERVICES
            .iter()
            .filter(|s| s.covers(41.9, 12.5))
            .map(|s| s.id)
            .collect();
        assert_eq!(covering, ["it-tinitaly"]);
    }
}
