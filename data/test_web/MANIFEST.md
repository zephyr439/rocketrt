# test_web: backlit / over-exposed rocket launch test footage

These are unseen test videos for the rocket detector. None of them show Long March or Qianfan launches.
They come only from NASA (images.nasa.gov) and Wikimedia Commons (public-domain NASA / U.S. Space Force uploads).

Common notes
- Clips (`clip*.mp4`) were re-encoded with libx264 at CRF 18 (preset medium, yuv420p) at the source resolution and frame rate. The audio was dropped.
- The NASA "isolated launch views" sources are b-roll strings of several cameras. Clips cut from them contain short black camera-name slate cards (about 2-3 s each) between shots, so skip or ignore all-black frames when scoring.
- `sheet*.jpg` files are 5x4 contact sheets of the matching clip, evenly spaced over its length. Each tile is labelled `clip mm:ss` / `src mm:ss`, so you can map it back to the source timeline.
- All time ranges below are in **source-file seconds**, unless they are marked as clip time.
- Original downloads larger than 300 MB were deleted after trimming, as instructed. You can download them again from the direct URL given.
- License notes
  - NASA material is generally not subject to copyright in the US. See the NASA media usage guidelines: https://www.nasa.gov/nasa-brand-center/images-and-media/
  - Some NASA "isolated view" b-roll strings also contain camera feeds provided by the launch provider. These are flagged per item below, and their copyright status may differ from NASA's own footage.
  - The NASA insignia/"meatball" shown in some frames is not covered by the public-domain status.

Backlight types: (1) sun in or next to the frame, flare or starburst; (2) silhouette against a bright sunrise/sunset sky; (3) hazy, washed-out or over-exposed sky with a bright plume; (4) sun glint on water.

---

## 1. artemis2_sls_sun_pad  (SLS / Artemis II, LC-39B, 2026-04-01, 6:35 pm EDT)
- Files
  - `artemis2_sls_sun_pad/clip.mp4` (1920x1080, 30 fps, 67.0 s, 53 MB)
  - `artemis2_sls_sun_pad/sheet.jpg`
  - The 1.71 GB original was deleted.
- Source page: https://images.nasa.gov/details/KSC-20260401-MH-AJN01-0001-Artemis_II_Isolated_Launch_Views-M19183
- Direct file (1080p "large" rendition): https://images-assets.nasa.gov/video/KSC-20260401-MH-AJN01-0001-Artemis_II_Isolated_Launch_Views-M19183/KSC-20260401-MH-AJN01-0001-Artemis_II_Isolated_Launch_Views-M19183~large.mp4
- Source rendition: 1920x1080, 30 fps, 2645.2 s (44:05)
- License/credit: NASA (KSC), public domain under the NASA media usage guidelines. Camera "PAO CS-2".
- Backlit window: src 381-448 s (06:21-07:28) = the whole clip.
  - src 381-421: SLS on the pad as a dark silhouette, with the sun directly beside the rocket. Lens flare and green ghost.
  - src ~421-430: ignition and liftoff right past the sun.
  - src 430-448: silhouetted exhaust cloud against the sun.
- Backlight type: **1 + 2** (sun in frame next to the rocket, full silhouette). This is the strongest item.
- Also in the source (not clipped): src ~230-275, sun flare on the pad camera next to Orion; src ~490-525, SLS tracking with a flare gradient.

## 2. roman_falconheavy_sunrise  (Falcon Heavy / Nancy Grace Roman Space Telescope, LC-39A, 2026-08-30, morning)
- Files
  - `roman_falconheavy_sunrise/clip.mp4` (launch window, 1920x1080, 30 fps, 210.0 s, 124 MB)
  - `roman_falconheavy_sunrise/sheet.jpg`
  - `roman_falconheavy_sunrise/clip_landing.mp4` (side-booster landings, 1920x1080, 30 fps, 60.0 s, 29 MB)
  - `roman_falconheavy_sunrise/sheet_landing.jpg`
  - The 737 MB original was deleted.
- Source page: https://images.nasa.gov/details/KSC-20260830-MH-AJN01-0001-Roman_Space_Telescope_Isolated_Launch_and_Landing_Views-M26246
- Direct file (1080p "large"): https://images-assets.nasa.gov/video/KSC-20260830-MH-AJN01-0001-Roman_Space_Telescope_Isolated_Launch_and_Landing_Views-M26246/KSC-20260830-MH-AJN01-0001-Roman_Space_Telescope_Isolated_Launch_and_Landing_Views-M26246~large.mp4
- Source rendition: 1920x1080, 30 fps, 1139.5 s (18:59)
- License/credit: NASA Image and Video Library, credited "NASA/SpaceX" (editor Amber Jean Notvest).
  - Shots slated "39A WEBCAST ..." (src ~95-165 s, which includes the sun-starburst shot) are SpaceX-provided camera feeds. Treat their reuse status as SpaceX/NASA, not plain public domain.
  - The other cameras are NASA's: OSB II PTZ, AE roof, Flag shot, VAB roof, NASA Causeway.
- Launch clip: src 110-320 s (01:50-05:20). Contents by source time:
  - 116-136: sun starburst right next to the fairing, then liftoff with the sun in frame ("39A WEBCAST HANGAR WIDE").
  - 137-164: hazy wide shot.
  - 170-191: golden haze, backlit pad and liftoff (OSB II PTZ).
  - 197-218: hazy, with the sun reflection at the frame bottom (AE roof).
  - 224-269: crowd silhouettes, and the rocket climbing into a glaring sky (Flag shot).
  - 275-305: golden backlit pad, and the rocket climbing past the sun glare (VAB roof).
  - 305-320: the rocket against a bright sky.
- Landing clip: src 926-986 s (15:26-16:26). Falcon Heavy side-booster landing(s) at the Cape landing zones in strong hazy back-light, with sun glint on the water (drone, VAB roof and Causeway cameras; contains black slates at clip 0-1 s, ~19-22 s and ~39-44 s).
- Backlight type: **1 + 2 + 3 + 4**.
- Also in the source (not clipped): src 55-65, orange glare; src 360-600, hazy orange-tinted long-range tracking.

## 3. mars2020_atlasv_glare  (Atlas V 541 / Mars 2020 Perseverance, SLC-41, 2020-07-30, 7:50 am EDT)
- Files
  - `mars2020_atlasv_glare/clip.mp4` (1280x720, 59.94 fps, 86.0 s, 26 MB)
  - `mars2020_atlasv_glare/sheet.jpg`
  - `mars2020_atlasv_glare/clip2.mp4` (1280x720, 59.94 fps, 202.0 s, 70 MB)
  - `mars2020_atlasv_glare/sheet_clip2.jpg`
  - The 991 MB original was deleted.
- Source page: https://images.nasa.gov/details/KSC-20200730-VP-MMS01-0001-Mars_2020_Live_Launch_Coverage_ISO_Broll_String-3254502
- Direct file (720p60 "large"; no 1080p rendition below the original): https://images-assets.nasa.gov/video/KSC-20200730-VP-MMS01-0001-Mars_2020_Live_Launch_Coverage_ISO_Broll_String-3254502/KSC-20200730-VP-MMS01-0001-Mars_2020_Live_Launch_Coverage_ISO_Broll_String-3254502~large.mp4
- Source rendition: 1280x720, ~59.94 fps, 1510.2 s (25:10)
- License/credit: NASA/Michelle Stone (KSC), public domain under the NASA media usage guidelines.
- clip.mp4 = src 14-100 s:
  - 14-48: the Atlas V on the pad and lifting off. The rocket is a dark silhouette against a yellow, sun-glared hazy morning sky, because the camera looks toward the low eastern sun.
  - 48-78: tracking in grey haze.
  - 82-100: ASOC camera, washed-out sky.
- clip2.mp4 = src 604-806 s:
  - 605-644: drone view looking east. Strong sun glint on the ocean behind the silhouetted pad; liftoff and climb against a bright sky.
  - 648-708: high-contrast pad close-up, with a bright plume against a dark frame.
  - 710-806: long-range tracker, totally over-exposed plume against a washed-out sky. The rocket is a small dot from ~780 s.
- Backlight type: **1 (glare) + 2 + 3 + 4**.

## 4. psyche_falconheavy_overexposed  (Falcon Heavy / Psyche, LC-39A, 2023-10-13, 10:19 am EDT, overcast)
- Files
  - `psyche_falconheavy_overexposed/clip.mp4` (1920x1080, 30 fps, 154.0 s, 62 MB)
  - `psyche_falconheavy_overexposed/sheet.jpg`
  - `psyche_falconheavy_overexposed/clip2.mp4` (1920x1080, 30 fps, 68.0 s, 30 MB)
  - `psyche_falconheavy_overexposed/sheet_clip2.jpg`
  - The 1.49 GB original was deleted.
- Source page: https://images.nasa.gov/details/KSC-20231013-VP-MMS01-0001-SpaceX_Psyche_ISO_BRoll_String_4K-WON_M1708
- Direct file (1080p "large"): https://images-assets.nasa.gov/video/KSC-20231013-VP-MMS01-0001-SpaceX_Psyche_ISO_BRoll_String_4K-WON_M1708/KSC-20231013-VP-MMS01-0001-SpaceX_Psyche_ISO_BRoll_String_4K-WON_M1708~large.mp4
- Source rendition: 1920x1080, 30 fps, 2354.4 s (39:14)
- License/credit: NASA/Michelle Stone, editor NASA/Isaac Watson (KSC), public domain under the NASA media usage guidelines. Both clipped windows come from NASA cameras ("UCS-7 AE Cam" and "Flag Shot").
- clip.mp4 = src 358-512 s (05:58-08:32), "UCS-7 AE Cam":
  - Liftoff under a bright overcast sky.
  - At src ~378-395 the frame is almost completely blown out to white, with only the plume and rocket faintly visible.
  - Then long-range tracking of a small bright plume and rocket through grey-white over-exposed haze and cloud, until ~505 s.
- clip2.mp4 = src 180-248 s (03:00-04:08), "Flag Shot": a nearly white over-exposed sky. The rocket and plume are visible at src 180-192, ~207 and ~222-232.
- Backlight type: **3** (extreme over-exposure / washed-out sky). There is no sun disk in frame.

## 5. antares_oa8_sun_haze  (Antares 230 / Cygnus OA-8, Wallops Pad 0A, 2017-11-12, 7:19 am EST, ~40 min after sunrise)
- Files
  - `antares_oa8_sun_haze/Launch_Replays_of_Antares_Rocket_with_Cygnus_OA-8_from_Wallops.webm` (original: VP9 1920x1080, 25 fps, 292.1 s, 33 MB)
  - `antares_oa8_sun_haze/clip.mp4` (1920x1080, 25 fps, 69.5 s, 21 MB)
  - `antares_oa8_sun_haze/sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:Launch_Replays_of_Antares_Rocket_with_Cygnus_OA-8_from_Wallops.webm
  - Commons gives the upstream as the NASA YouTube video J62UtiV4x6M; it was not downloaded from YouTube.
- Direct file: https://upload.wikimedia.org/wikipedia/commons/e/ea/Launch_Replays_of_Antares_Rocket_with_Cygnus_OA-8_from_Wallops.webm
- License/credit: Public domain, {{PD-USGov-NASA}}. Author: NASA (Wallops Flight Facility).
- clip.mp4 = src 0-69.5 s:
  - The camera looks toward the low morning sun.
  - Liftoff, then the rocket climbs into a bright hazy sky.
  - At src 22-30 the rocket passes right in front of the sun glare (bright orange halo).
  - From 30 s on, the sky is grey-white and washed out, with only a small bright plume.
- The source also has over-exposed plume tracker shots at src 190-205 (not clipped).
- Backlight type: **1 + 3**.

## 6. nrol91_deltaivheavy_washout  (Delta IV Heavy / NROL-91, Vandenberg SLC-6, 2022-09-24, 3:25 pm PDT)
- Files
  - `nrol91_deltaivheavy_washout/NROL-91_Launch_B-Roll_860794.webm` (original: VP9 1920x1080, 29.97 fps, 151.2 s, 22 MB)
  - `nrol91_deltaivheavy_washout/clip.mp4` (1920x1080, 29.97 fps, 50.0 s, 14 MB)
  - `nrol91_deltaivheavy_washout/sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:NROL-91_Launch_B-Roll_(860794).webm
  - The original is on DVIDS: https://www.dvidshub.net/video/860794
- Direct file: https://upload.wikimedia.org/wikipedia/commons/2/23/NROL-91_Launch_B-Roll_%28860794%29.webm
- License/credit: Public domain, {{PD-USGov-Military-Air Force}}. U.S. Space Force video by Senior Airman Daniel Sanchez, VIRIN 220924-F-WY757-001.
- clip.mp4 = src 30-80 s:
  - The Delta IV Heavy is a dark silhouette against an almost white, over-exposed hazy sky: liftoff at src 33-40, and a second camera at src 57-80.
  - After ~80 s the sky turns normal blue.
- Backlight type: **2 + 3** (silhouette against a blown-out bright sky; no sun disk).

---

## Candidates checked and rejected (not downloaded or deleted)

Each of these was previewed from a low-resolution rendition with ffmpeg contact sheets.
- **NASA IMAP isolated views** (Falcon 9, 2025-09-24, about 15 min after sunrise): some mild hazy tracker shots, but no sun or silhouette near the rocket. Too weak.
- **NASA Crew-10 isolated launch and landing views** (2025-03-14, near sunset): mostly normal blue-sky tracking.
- **NASA GOES-U isolated views** and **CRS-30 ISO**: normal daylight.
- **NASA STS-134 launch** (800x450): only a few seconds of hazy sky and water glint.
- **NASA STS-135 long-range tracking** (GRC-2023-CM-0250): behind-the-scenes footage of the tracking crew, with the shuttle tiny in the background.
- **Artemis II WB-57 visible** and **SCIFLI supercut**: airborne and long-range views with only mild glow.
- **Orion EFT-1 "Liftoff of Orion"** (Commons): light dawn haze, weaker than the items kept.
