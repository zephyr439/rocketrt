# test_web2: more backlit / over-exposed rocket launch test footage (held-out, never for training)

This is a second batch, added to `data/test_web` (which is unchanged). It contains 7 videos.

- None of them repeat a mission, rocket family or launch site from `test_web`. That earlier set had SLS, Falcon Heavy x2, Atlas V, Antares and Delta IV Heavy, from KSC/CCSFS, Wallops and Vandenberg.
- None of them show Long March or Qianfan launches.
- New rockets: Soyuz-2.1a/Progress, Soyuz-2.1b, Angara-A5, Ariane 5, H3, LVM3 and Delta II Heavy.
- New sites: Baikonur, Plesetsk, Kourou, Tanegashima, Sriharikota and SLC-17 (Cape Canaveral).

Common notes
- Clips (`clip*.mp4`) were re-encoded with libx264 at CRF 18 (preset medium, yuv420p). The audio was dropped.
  - All clips keep the source resolution and frame rate, except H3 TF2: its 4K source was downscaled to 1920x1080 for the clip, and the 4K original is kept.
- `sheet*.jpg` files are contact sheets of the matching clip, evenly spaced. Each tile is labelled with **source-file seconds**.
- All time ranges below are in **source-file seconds** unless marked otherwise.
- Originals larger than 300 MB were deleted after trimming. You can download them again from the direct URL given.
- Backlight types: (1) sun in or next to the frame, flare or starburst; (2) silhouette against a bright sunrise/sunset sky; (3) hazy, washed-out or over-exposed sky with a bright plume; (4) sun glint on water.
- Every source is a direct file download: images-assets.nasa.gov or upload.wikimedia.org. Nothing was taken from YouTube, Bilibili, X, etc.
  - Some Commons files originally came from YouTube channels that use CC BY. The YouTube licence was license-reviewed on Commons, and the files were downloaded from Commons, not from YouTube.

Total size: about 675 MB.

---

## 1. progress96_soyuz_baikonur_sunset  (Soyuz-2.1a / Progress 96, Baikonur, 2026-09-16, evening, sun a few degrees above the horizon)
- Files
  - `clip.mp4`: src 600-800 s (1920x1080, 30 fps, 200.0 s, 88 MB). Pad cameras at sunset.
  - `clip_launch.mp4`: src 1124-1296 s (1920x1080, 30 fps, 172.0 s, 57 MB). Liftoff and ascent.
  - `sheet.jpg` (for clip.mp4) and `sheet_launch.jpg`.
  - The 1.19 GB original was deleted.
- Source page: https://images.nasa.gov/details/iss075m262591314_Progress_96_Cargo_Spacecraft_Launch_260916
- Direct file (1080p "large"): https://images-assets.nasa.gov/video/iss075m262591314_Progress_96_Cargo_Spacecraft_Launch_260916/iss075m262591314_Progress_96_Cargo_Spacecraft_Launch_260916~large.mp4
- Source rendition: 1920x1080, 30 fps, 1843.7 s (NASA TV launch broadcast).
- License/credit: NASA Image and Video Library (JSC), credit "NASA".
  - **Caveat:** the launch-site camera views in NASA's Baikonur broadcasts are provided by Roscosmos. Treat this as NASA/Roscosmos imagery, not plain US-government public domain. This is the same situation as the SpaceX-feed caveat in `test_web`.
- Backlit windows:
  - src 610-662: camera looking straight into the setting sun. The Soyuz on the pad is a **black silhouette with the sun disc right beside its nose**, with flare. This is the strongest part.
  - src 665-690 and 750-785: side view of the pad. The rocket is mostly in shadow against an orange sunset gradient sky.
  - src 690-712: green-nosed close-up, sun-lit, **not backlit**.
  - src 712-748: wide pad shot with the sun directly behind or next to the rocket, starburst, silhouetted towers.
  - src 785-800: distant golden-haze view.
  - Launch clip:
    - src 1128-1140: liftoff, distant golden haze and a close pad camera.
    - src 1141-1170: tracking against a low-sun hazy sky, with flare from the plume.
    - src 1172-1200: dark-exposed sky with a bright plume.
    - src 1200-1296: small plume and booster separation in a washed-out blue-grey haze.
- Backlight type: **1 + 2** (pad clip); **3** (launch clip).
- What is different from `test_web`: a new rocket family (Soyuz with Progress) and a new site (Baikonur steppe). These are Roscosmos fixed pad cameras, and the sun disc sits next to a rocket standing on its pad at sunset.

## 2. ariane5_va248_kourou_sunset  (Ariane 5 ECA / VA248, T-16 + Eutelsat 7C, ELA-3 Kourou, 2019-06-20 21:43 UTC = 18:43 local, at sunset)
- Files
  - `Arianespace_TV_VA248_Launch_Sequence.webm`: original, VP9 1280x720, 25 fps, 70.1 s, 7.9 MB.
  - `clip.mp4`: src 17-54 s (1280x720, 25 fps, 37.0 s, 7 MB).
  - `sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:Arianespace_TV_VA248_Launch_Sequence.webm
- Direct file: https://upload.wikimedia.org/wikipedia/commons/7/78/Arianespace_TV_VA248_Launch_Sequence.webm
- License/credit: **CC BY 3.0**, author **Arianespace** (Arianespace TV). Credit: "Arianespace, CC BY 3.0".
- Backlit window: src 17-53.
  - 17-24: liftoff, with the exhaust cloud lit orange against a dusky sky.
  - 25-28: close-up of the plume only (no rocket body).
  - 29-34: tracking shot; the rocket body is dark against a hazy, bright evening sky.
  - **35-46: wide shot. The rocket and its dark smoke trail are silhouetted against a golden sunset sky with sun glare low on the left.** This is the strongest part.
  - 47-53: close tracking shot, bright plume against a dusky blue sky with glow.
  - src 0-16 contains pre-launch close-ups that are not backlit.
- Note: there is a small mission-elapsed-time box in the top-right corner. Shots change every few seconds.
- Backlight type: **2** (+ glare, 1).
- What is different: a new rocket (Ariane 5), agency (Arianespace/ESA) and site (Kourou, tropical coast), with a true sunset silhouette.

## 3. h3_tf2_tanegashima_sun_haze  (JAXA H3 Test Flight 2, Yoshinobu LP-2, Tanegashima, 2024-02-17, about 09:22 JST)
- Files
  - `H3_TF2_launch_Tanegashima_TaneSola_VYQnBwZcMc0.webm`: original, VP9 3840x2160, 29.97 fps, about 182 s, 126 MB. The container has no duration field; the duration was counted from the packets.
  - `clip.mp4`: src 0-72 s, **downscaled to 1920x1080**, 29.97 fps, 72.0 s, 53 MB.
  - `sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:VYQnBwZcMc0-H3ロケット試験機2号機(VEP-4CE-SAT-IETIRSAT)打上げ_種子島宇宙センター.webm
- Direct file: https://upload.wikimedia.org/wikipedia/commons/1/11/VYQnBwZcMc0-H3%E3%83%AD%E3%82%B1%E3%83%83%E3%83%88%E8%A9%A6%E9%A8%93%E6%A9%9F2%E5%8F%B7%E6%A9%9F%28VEP-4CE-SAT-IETIRSAT%29%E6%89%93%E4%B8%8A%E3%81%92_%E7%A8%AE%E5%AD%90%E5%B3%B6%E5%AE%87%E5%AE%99%E3%82%BB%E3%83%B3%E3%82%BF%E3%83%BC.webm
- License/credit: **CC BY 3.0**, via the Commons {{YouTube CC-BY}} tag (license-reviewed 2025-02-24). Author: **Tane Sola たねそら** (YouTube @tanesola6741, video VYQnBwZcMc0). Credit: "Tane Sola (たねそら), CC BY 3.0".
- Backlit window: src 0-70.
  - 0-12: distant pad seen against a bright, hazy morning sea and sky; low-contrast backlit towers.
  - 12-22: liftoff into hazy glare.
  - 24-34: rocket climbing above dark, silhouetted hills into a bright cloudy sky.
  - **36-44: the sun disc is in frame (upper right), right next to the climbing rocket and its trail.**
  - 44-66: rocket and plume inside washed-out grey-white haze and cloud.
  - 66-72: bluer sky.
  - Not clipped: src 158-182 also has the sun in frame, but only the smoke trail, no rocket.
- Backlight type: **1 + 3** (+ a 2-like silhouette at 0-34).
- What is different: a new rocket (H3), agency (JAXA) and site (Tanegashima). It is an amateur handheld/tripod telephoto view from a public viewing spot, and the rocket climbs past the sun.

## 4. soyuz21b_plesetsk_sun_liftoff  (Soyuz-2.1b / Fregat with Gonets-M, Plesetsk, 2020-09-28, daytime with a low autumn sun)
- Files
  - `Launch_of_the_Soyuz-2.1b_at_Plesetsk_28-09-2020.webm`: original, VP9 1920x1080, 25 fps, 77.8 s, 45 MB.
  - `clip.mp4`: src 57-67 s (1920x1080, 25 fps, 10.0 s, 6.5 MB).
  - `sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:Launch_of_the_Soyuz-2.1b_launch_vehicle_at_the_Plesetsk_cosmodrome_(28-09-2020).webm
- Direct file: https://upload.wikimedia.org/wikipedia/commons/a/ab/Launch_of_the_Soyuz-2.1b_launch_vehicle_at_the_Plesetsk_cosmodrome_%2828-09-2020%29.webm
- License/credit: **CC BY 4.0**, Ministry of Defence of the Russian Federation (mil.ru). Credit: "Ministry of Defence of the Russian Federation (mil.ru), CC BY 4.0".
- Backlit window: **src 57.2-67.0**, which is the whole clip and is short.
  - A low wide-angle camera looks toward the sun. There is a **sun starburst in frame just left of the pad mast**.
  - The Soyuz on the pad and at liftoff is a dark silhouette against the bright sky. It climbs out of the top of the frame at about 66 s.
  - The rest of the original is not backlit: rollout and erection in daylight (0-35), a front-lit launch view (42-51), and close-ups (52-57).
- Backlight type: **1 + 2**.
- What is different: a new site (Plesetsk, taiga) and a ground-level fisheye camera, with the sun in frame during liftoff. It is in the Soyuz family like item 1, but shows a different variant, site and camera geometry.

## 5. angara_a5_plesetsk_sunglare  (Angara-A5, Plesetsk, 2025-06-19)
- Files
  - `Launch_of_the_Angara-A5_from_the_Plesetsk_cosmodrome_2025-06-19.webm`: original, VP9 1920x1080, 50 fps, 58.3 s, 60 MB.
  - `clip.mp4`: src 0-34 s (1920x1080, 50 fps, 34.0 s, 37 MB).
  - `sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:Launch_of_the_Angara-A5_from_the_Plesetsk_cosmodrome_(2025-06-19).webm
- Direct file: https://upload.wikimedia.org/wikipedia/commons/6/63/Launch_of_the_Angara-A5_from_the_Plesetsk_cosmodrome_%282025-06-19%29.webm
- License/credit: **CC BY 4.0**, from mil.ru (Ministry of Defence of the Russian Federation). Commons lists the individual camera operator as unknown. Credit: "Ministry of Defence of the Russian Federation (mil.ru), CC BY 4.0".
- Backlit windows:
  - **src 0-2.5:** pad camera into the sun. Blown-out sun glare directly behind the service tower, with ground fog or steam, and the rocket partly visible at the tower.
  - src 2.5-6: rocket and tower against a bright hazy sky.
  - **src 17-26:** elevated camera with a blown-out white sky in the upper right (sun just outside the frame). Ignition, liftoff and climb into the glare.
  - src 27-34: close-ups against a bright sky.
  - src 7-16 and 36-58 are ordinary front-lit blue sky. Only 7-16 is inside the clip.
- Strength: **moderate**. The glare windows are short, about 12 s in total.
- Backlight type: **1 + 3**.
- What is different: a new heavy rocket (Angara-A5, with a distinctive 4+1 core layout and a large pad tower) and a summer morning sun at Plesetsk.

## 6. lvm3_m6_sriharikota_fog_washout  (ISRO LVM3-M6 / BlueBird Block-2, Second Launch Pad, SDSC-SHAR Sriharikota, 2025-12-24 08:55:30 IST, foggy and hazy morning)
- Files
  - `LVM3-M6_BlueBird_Block-2_Lift-off_and_Onboard_Camera_Video.webm`: original, VP9 1920x1080, 25 fps, 58.9 s, 9.3 MB.
  - `clip.mp4`: src 9-29.5 s (1920x1080, 25 fps, 20.5 s, 10 MB).
  - `sheet.jpg`
- Source page: https://commons.wikimedia.org/wiki/File:LVM3-M6_–_BlueBird_Block-2_Mission_–_Lift-off_&_Onboard_Camera_Video.webm. The original was published by ISRO at https://www.isro.gov.in/Mission_LVM3M6_Liftoff_video.html.
- Direct file: https://upload.wikimedia.org/wikipedia/commons/2/29/LVM3-M6_%E2%80%93_BlueBird_Block-2_Mission_%E2%80%93_Lift-off_%26_Onboard_Camera_Video.webm
- License/credit: Commons {{ISRO}} tag. Under the ISRO copyright policy / GODL-India, the material "may be reproduced free of charge in any format or media without requiring specific permission" if the source is acknowledged prominently and it is not used in a misleading or derogatory way. Credit: "Indian Space Research Organisation (ISRO)".
- Backlit window:
  - src 9-15: pad close-ups in fog and haze (low contrast, not really backlit).
  - src 16-20: liftoff in mist.
  - **src 21-29.3:** tracking camera. The LVM3 climbs into a **uniform grey-white, washed-out haze**. The two S200 booster plumes are bright, and the core and fairing are only faintly visible. This is a hard type-3 case.
  - From 29.3 s the video cuts to title cards and onboard cameras (not useful).
- Backlight type: **3**.
- What is different: a new rocket (LVM3), agency (ISRO) and site (Sriharikota, India), in fog/overcast washout rather than sun glare.

## 7. delta2heavy_grail_haze_tracking  (Delta II Heavy 7920H / GRAIL, SLC-17B Cape Canaveral, 2011-09-10 09:08 EDT, morning)
- Files
  - `clip.mp4`: src 28-162 s (1920x1080, 59.94 fps, 134.0 s, 199 MB).
  - `sheet.jpg`
  - The 1.02 GB original was deleted.
- Source page: https://commons.wikimedia.org/wiki/File:Launch_of_Gravity_Recovery_and_Interior_Laboratory_(GRAIL).webm. Commons gives the upstream as the NASA/KSC High Definition Gallery.
- Direct file: https://upload.wikimedia.org/wikipedia/commons/d/d1/Launch_of_Gravity_Recovery_and_Interior_Laboratory_%28GRAIL%29.webm
- Source rendition: VP9 1920x1080, 59.94 fps, 176.6 s.
- License/credit: **Public domain**, {{PD-USGov-NASA}}. Author: NASA/KSC.
- Backlit window: src 28-155.
  - 28-44: rocket climbing through a bright, hazy cloud deck.
  - **45-58:** long-range tracker. A dark rocket against a flat grey, over-exposed hazy sky, with a bright plume.
  - 60-112: close long-range tracker. Bright plume and the side-lit vehicle (core plus strap-ons, SRB jettison) against a grey-blue haze. Medium strength.
  - 113-120: normal blue sky with a contrail.
  - **121-153: almost completely blown-out white sky with the huge bright exhaust plume.** The vehicle itself is hard or impossible to see here, so it is useful as an "over-exposed, plume only" stress case.
  - 155-162: grey cloud and plume.
  - src 162-177 (not clipped) is an animation.
- Strength: **moderate**. There is no sun disc in frame.
- Backlight type: **3**.
- What is different: a new rocket (Delta II Heavy with nine solid strap-ons, a very different silhouette from the existing six) and a new pad (SLC-17B), seen through morning-haze long-range tracking optics at 59.94 fps.

---

## Candidates checked and not kept

Each was previewed with ffmpeg contact sheets: frame seeks over HTTP, or full low-resolution renditions.

Runners-up: backlit, but dropped for diversity or licence reasons. They are not in this folder.
- **H3 F7 / HTV-X1 NASA broadcast** (images.nasa.gov `iss073m262982344_JAXA_Launches_New_Cargo_Ship_To_The_International_Space_Station_251025`, 720p).
  - src ~40-905: pad camera with strong **sun glint on the sea** behind the H3 (type 4). src 924-928: liftoff into an almost white sky. src 942-1050: grey haze tracking.
  - Dropped because it is the same rocket as item 3, has a JAXA telemetry overlay, and is a JAXA-provided feed with unclear reuse terms.
- **Soyuz-2.1v, Plesetsk 2019-07-10** (Commons, mil.ru CC BY 4.0, file "Пуск ракеты-носителя «Союз-2.1В» с космодрома Плесецк.webm").
  - src 69-83: a strong dark silhouette against a bright cloudy sky (type 2/3).
  - Dropped to avoid a third Soyuz/Plesetsk item.
- **STS-135 Launch Replay – UCS-15** (Commons, PD NASA, 720p).
  - src 27-62: the Space Shuttle climbing into a bright overcast sky (type 3, moderate).
  - Dropped because it is weaker than the kept items.

Rejected as not backlit enough, or otherwise unsuitable:
- **SDO 2010 sundog**
  - NASA's KSC SDO launch video (ksc_021110_sdo_launch, 800x450) is ordinary daylight with no sundog.
  - The famous sundog/shockwave clip was filmed by a private spectator and has no free licence, so it was not used.
- **Arianespace (CC BY 3.0) on Commons**
  - VS21 (Soyuz at Kourou at sunset, overcast and grey): weak.
  - VA247: the sky is white, but the rocket is almost invisible.
  - VA246: haze only.
- **ICESat-2 Delta II**: night or fog, with burned-in captions.
- **Other Plesetsk (mil.ru) launches**
  - Soyuz-2.1a 2020-02-20: overcast.
  - Soyuz-2.1b 2019-09-26: grey overcast.
  - Angara-1.2 2025-03-16: snowy, white overcast, only 21 s.
  - Angara-1.2 2025-08-21: normal daylight.
- **NASA isolated views**
  - Boeing OFT-2 (Atlas V N22): grey overcast, weak.
  - Sentinel-6 (USSF, Vandenberg): blue sky.
  - GOES-T and Boeing CFT: normal daylight.
  - Crew-11 helicopter: ocean behind the rocket, no glint.
  - TRACERS: SpaceX webcast overlay, normal light.
- **NASA / Commons liftoff clips**
  - TESS, GOES-S, OSIRIS-REx: front-lit evening light.
  - CRS-10: overcast, weak.
  - STS-133: 800x450, mostly blue sky.
- **Other sources**
  - TROPICS / Electron NASA broadcast: ordinary daylight, Rocket Lab feed.
  - NASA Wallops B-roll 2025 (SVS 14832): Antares only, normal light.
  - H-IIA F40 fan video (CC BY 3.0): blue sky.
  - PSLV-C51 (ISRO, 720x576): mild haze only.
  - Falcon 9 Iridium-4 "as seen from Santa Barbara" (CC BY 2.0): twilight, and the rocket is a dot.
- **Licence or format problems**
  - ESA Vega-C Biomass (sunrise) videos on esa.int: credited to Arianespace with "No ESA licences available", so no clear licence.
  - DVIDS (e.g. Vulcan): downloads need a login, and the files were not found on Commons.
  - Soyuz MS-22 timelapse (CC BY-SA 4.0): 515 MB, portrait, twilight only.
