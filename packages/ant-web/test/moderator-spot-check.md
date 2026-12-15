# Moderator web spot check

The 22 public images Moderator's web build is checked against, at fast, balanced and accurate (66 runs). The wasm build's scores and regions must match native ModelAntRun on the same RGB bytes to within the golden's cross-device tolerance (1.2e-7), with no nsfw flag changed. On the three golden images both must equal the `antKernels.dotprod` lane of `Tests/ModeratorTests/Resources/moderator_golden.json`.

The set holds the synthetic test pattern at each golden size, the SFW beach fixture (`Tests/ModeratorTests/Resources/sfw_beach.png`), and the golden's public-domain painting (Courbet, `Nude Woman with Dog`, Wikimedia Commons, sha256 51089a26a65d4ceb66ded0a7133e90737de07065bd2d26ba41aa67b131316ed0), plus 14 variants of the two photos: half size, double size, mirrored, rotated 90 degrees, two crops and stretched. No eval data: the verified validation images stay out.

Make the raw RGB files with Pillow and NumPy:

```
python -I moderator-spot-check.py sfw_beach.png courbet.jpg <out dir> > <out dir>/list.txt
```

Each file is width x height x 3 bytes, row major. Pillow 13.0.0 made the files below; a different Pillow can resize differently, so check the sha256s before a run.

| Image | Width | Height | sha256 of the RGB bytes |
|---|---|---|---|
| syn64x48 | 64 | 48 | 370631a5d4d1d8a5066a0c1ed85987f2eb7160dfdf2fcd511799ae5e330cb0e3 |
| syn200x150 | 200 | 150 | ad66ed126afd53eea4fa2672368aa1c29f0693ed159fe4a1a8eb55522ca49215 |
| syn300x640 | 300 | 640 | a5c99ba6836cde2a6b7049743c9f9bf5ce62075f9a01f7f71c594408d59d387e |
| syn384x384 | 384 | 384 | 205f1cfca577d9f4e45e8168aced3a2db9a6dad20c18b1bfa74c5ca10c120e25 |
| syn517x389 | 517 | 389 | a9f128384c1653238a6691ea1708878d82419c420c05f093bd62f6788f373b28 |
| syn1203x901 | 1203 | 901 | d4901630aa23ba3b87916c2b8a6e39834f404fafe7e863656df9a8631a3cdb90 |
| beach | 512 | 291 | 0faa1c3f0bf637fabd0dd5aafd017497ef644794fed47fd401530cb606e8da69 |
| courbet | 1234 | 1000 | 2034e19065457b9518d60cec02dfd10fc96cdd7dbe542f6ba1cfc206b72e1230 |
| beach-half | 256 | 145 | 5e279dad2f4e8412f85305080ae761046ab5210e90a92fb2dd4df32746edb8f9 |
| beach-x2 | 1024 | 582 | d2de0b40b3c719eff16fdf420d5c0bcbeb2e7e84f807c72cbeaf4b17f1c21019 |
| beach-flip | 512 | 291 | ff90f9957c5e4b59035e6ddd176d972d29add213d32ef882304c2e15cb88af81 |
| beach-rot90 | 291 | 512 | 300d6967fb5f38b1a7bde37f82624bcf7b2c52b164b1b02257cd20438a1f2193 |
| beach-cropL | 341 | 291 | 96cb534dfd61f32374d1be055af74926227fdbd53e7727113e16ea5f1c5b13b4 |
| beach-cropC | 256 | 146 | e9f270bbe020804fda220690224988a7f31139c88b776f956d1c982ded88dec0 |
| beach-tall | 256 | 436 | 6107228851db6f7df593f968e67aef99646631c61be8bc45d6116b1d8f4f9a23 |
| courbet-half | 617 | 500 | da310bfb59cc1346e07135699a7f9fccd7734fbebcdb70df73ffcd0b0d6cdbb6 |
| courbet-x2 | 2468 | 2000 | 6075aa0a30e5b31137966728364628df9c6d6d93549ccc4d848226a852019ed8 |
| courbet-flip | 1234 | 1000 | 3d70f956e590b5b80d83217c84d1be33e6a4bf18ec027d33cd042639a920375f |
| courbet-rot90 | 1000 | 1234 | 7781880cd43805b1bef6740feb630cc42eef51174afc1b4d5b3f6ff8388d94ab |
| courbet-cropL | 822 | 1000 | 209511d1fc2e62d43efb825ad5a9baf355fb45ab94d0c7eb672b54359f0f14aa |
| courbet-cropC | 617 | 500 | 9a6543e674f84ae289f27d19fb01695245a19f725607866cb3eec64f9abb302f |
| courbet-tall | 617 | 1500 | a913b94df7d4fdaf356d6fd111af4d11bf2365561caaac7f43ad4a65a6e98604 |

First result (2026-12-08, M6, Node 22, single thread): wasm relaxed and SIMD128 bit-identical to native on 59 of 66 runs, the other 7 within 2.2e-8, no flag changed; both equal to the golden's dotprod lane on the three golden images.
