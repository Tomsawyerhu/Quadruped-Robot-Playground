# Injured pedestrian asset

This posed fictional adult is a static inspection-scene prop. The adult has clothing,
a pained facial expression and a localized red forearm mark. The clothing, body and
facial expression are baked into a Z-up mesh in meters at `/InjuredPedestrian`.
The pose extends along the local X axis with the head at the positive end.
The face is tilted toward the positive local Y side. The origin sits on the
support plane. Use the source USD alongside its relative `textures/` directory.

## Provenance

The body was made in Blender 4.5.15 LTS with the official MPFB 2.0.18 generator.
The body template, eyes, skin, hair and clothing originate in the MakeHuman
Community system asset pack. The facial deformation targets are the MakeHuman
Community Faceunits01 pack. The baked mesh and its bundled textures are available
under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
[MakeHuman asset license](https://www.makehumancommunity.org/about/license.html).
[MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html).
[MakeHuman Faceunits01](https://static.makehumancommunity.org/assets/assetpacks/faceunits01.html).
[MPFB 2.0.18](https://github.com/makehumancommunity/mpfb2/tree/v2.0.18).

- `middleage_asian_male.mhmat` with the pack's underlying skin texture.
- `high-poly.mhclo` (Eyes)
- `eyebrow001.mhclo` (Eyebrows)
- `eyelashes01.mhclo` (Eyelashes)
- `tongue01.mhclo` (Tongue)
- `teeth_base.mhclo` (Teeth)
- `short01.mhclo` (Hair)
- `male_casualsuit06.mhclo` (Clothes)
- `shoes01.mhclo` (Clothes)

The baked expression uses these Faceunits01 weights. `browDownLeft` 0.75, `browDownRight` 0.64, `browInnerUp` 0.34, `eyeSquintLeft` 0.64, `eyeSquintRight` 0.82, `eyeBlinkLeft` 0.17, `eyeBlinkRight` 0.28, `noseSneerLeft` 0.33, `noseSneerRight` 0.21, `cheekSquintRight` 0.42, `jawOpen` 0.21, `mouthStretchLeft` 0.46, `mouthStretchRight` 0.34, `mouthFrownLeft` 0.34, `mouthFrownRight` 0.28, `mouthUpperUpLeft` 0.31.
The lying pose and the localized forearm mark were authored for this benchmark.
No scene, environment lighting or camera is included in the asset layer.

Source archive SHA-256 checksums

- MakeHuman system assets `b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107`.
- Faceunits01 `d113107bd7eb59f3af4df6fc0ec29bfcc593f496d0b336aec14f086a80ce7146`.

## Material revision 2

The solid skin, clothing, boots, eye, tongue and teeth surfaces explicitly use
opacity 1. Hair, eyebrows and eyelashes retain their source alpha with an opacity
threshold. The change updates the material binding for the original baked
geometry and preserves the positions, pose and source texture pixels.

## Material revision 3

Two source RGB diffuse maps were toned for the native street's direct sunlight.
Their linear-light RGB values were multiplied by 0.52 for skin and 0.64 for
clothing and encoded back to sRGB. The original pixel dimensions, UV coordinates,
surface details, normal maps, alpha cutouts and facial geometry are unchanged.
