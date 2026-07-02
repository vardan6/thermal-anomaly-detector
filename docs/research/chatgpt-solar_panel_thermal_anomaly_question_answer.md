# Solar Panel Thermal Anomaly Detection: Panel Polygon Extraction and Anomaly Pipeline

## User Question

I have around 400 thermal images taken from a rover robot while driving through a solar panel plant. I also have RGB equivalents taken from a separate camera at the same time. The RGB and thermal images are not exactly the same because the cameras have slightly different angles, and the RGB image area may be slightly larger than the thermal image area. However, they represent the same scene at the same time.

My goal is to detect several types of anomalies on solar panels. The most important anomalies are located on the photovoltaic surface area of the panel itself, not on the surrounding objects.

In the thermal images, I can see cases where some photovoltaic cells, around 10–20 cm in size, are slightly hotter. The temperature difference is small, and the borders are blurred rather than sharp. In some cases, a few closely placed cells are slightly hotter together. There are also some warmer or colder lines going through the middle of panels, as well as hot dots.

In the RGB images, some of these hot dots look like bird droppings. I need the correct word for this: bird poop or bird droppings. Sometimes the droppings appear as a big dot with a dripping or streaking line, for example 20–30 cm long. There can also be different types of dirt, usually from a centimeter to a few dozen centimeters, though these cases are rare.

The first priority is to detect only the solar panel surface area. I do not want to include panel borders, foundations, metallic construction, sky, grass, stones, or other surrounding objects. These other objects may be interesting later, but they should be handled separately.

My main interest is to segment each individual solar panel as an exact polygon. The solar plant consists of many panels arranged together. One panel can be around 1–2 meters in size. In the image, because the photo is taken at an angle, each panel appears as a trapezoid or polygon. I want the full inner polygon of each individual panel, specifically the photovoltaic surface area. This is needed because the subtle anomalies are inside this area.

Edges may also be considered separately. For example, if there is a strong thermal difference near an edge, that may be interesting by itself. Objects surrounding the panels, such as construction pieces or mounting structures, may also have anomalies, but we should define separately what counts as an anomaly there. For now, these are lower priority.

I am considering preprocessing the thermal images to enhance their parameters so that object detection or segmentation works better. I want to apply an algorithm or AI/ML model to detect the panels themselves and return their exact polygonal coordinates. I am wondering whether there are already available trained models that can detect solar panels from thermal images. I need the best possible result because the final target is anomaly detection on solar panels.

We have already done some research and some processing on the images, but I do not think the current result works well. It highlights some objects that appear in some images and not in others, and I am not sure whether these highlighted objects are stones, grass, or something else. I do not need those objects. I want to process solar panels separately with higher priority.

Also, panel intersections may appear in different colors because they have different temperatures, or because gaps between panels are much colder. Sometimes the sky can be seen through gaps, and it appears cold. All of this should be excluded.

Does this solution seem like the right approach? What is the best way to detect the panel inner polygons and then detect anomalies only inside the panel surface area?

---

## Answer

The word you need is **bird droppings**. More technical terms are **bird soiling**, **droppings**, or **guano deposits**. If it makes a line after the main spot, call it a **dropping streak**, **soiling streak**, or **runoff streak**.

Your instinct is correct: **do not start by detecting anomalies in the full image**. First detect the **solar panel inner surface polygon**, then analyze only inside that polygon. Otherwise, the model may mark stones, grass, sky gaps, metal frames, shadows, mounting structures, and cold gaps as “interesting objects.”

## Main Conclusion

For your exact case — **ground rover, thermal images, angled trapezoid panels, only around 400 photos, and the need for exact panel polygons** — I would not rely on an already trained public model as the final solution.

There are public photovoltaic thermal datasets and models, but most are for **module-level anomaly classification**, **hotspot detection**, or **bounding boxes**, not for exact inner panel polygon segmentation from ground-level rover thermal images.

For example, the Raptor Maps InfraredSolarModules dataset has 20,000 small 24×40 infrared module images with 12 classes such as Cell, Cell-Multi, Cracking, Diode, Shadowing, Soiling, Offline-Module, and No-Anomaly, but it is not designed to output exact panel polygons in your scene.

Roboflow also has many solar/thermal datasets and some pretrained models, including object detection and instance segmentation projects, but quality and domain consistency are uncertain. They are mostly useful as bootstrapping material, not as a guaranteed final detector.

The best practical route is:

> **Train your own panel segmentation or oriented-box model on your 400 images, using SAM2, Label Studio, or CVAT to speed up polygon labeling.**

## Best Pipeline for Your Problem

### 1. Treat Panel Polygon Detection as a Separate First-Class Task

Create a model whose only job is:

> Given a thermal image, find each individual photovoltaic module or panel and output its inner active-area polygon.

Suggested classes:

| Class | Meaning | Priority |
|---|---|---:|
| `panel_inner_active_area` | Silicon / photovoltaic surface only, excluding metal frame and gaps | Highest |
| `panel_frame` | Visible border/frame, optional | Medium |
| `gap_between_panels` | Cold gaps, sky, or background between modules | Optional |
| `mount_structure` | Metal supports, brackets, rails | Optional |
| `background` | Grass, stones, sky, soil, construction | Implicit |

Do **not** include anomalies in this first model. Its only goal is to produce clean panel masks or polygons.

Recommended model options:

| Option | What it gives | Score for this use case | Notes |
|---|---|---:|---|
| **YOLO segmentation fine-tuned on your panels** | Mask/contour per panel | **9/10** | Best production baseline. Instance segmentation returns masks/contours for individual objects, which matches the panel-shape task well. |
| **YOLO-OBB fine-tuned on your panels** | Four corner points of a rotated rectangle / trapezoid-like box | **8.5/10** | Excellent if each panel can be approximated by a quadrilateral. |
| **SAM2-assisted labeling and tracking** | Good masks from clicks/boxes | **8/10 as labeling tool, 6/10 as automatic detector** | Strong for promptable segmentation and tracking, but usually needs prompts or a detector in front of it. |
| **SegFormer / DeepLab / U-Net semantic segmentation** | Pixel mask, not individual instances by default | **7.5/10** | Good for “panel vs background,” but requires post-processing to split neighboring panels. |
| **Classical OpenCV only: Hough lines, contours, thresholding** | Geometric quadrilaterals | **5.5/10** | Useful as post-processing, but probably not robust enough alone for varied thermal ground images. |

Preferred implementation:

```text
YOLO segmentation
    ↓
mask prediction
    ↓
contour extraction
    ↓
polygon simplification
    ↓
quadrilateral or 4–8 point polygon
```

The model predicts a panel mask. Then you convert the mask to a polygon using contour extraction, simplify it to 4–8 points, and optionally force a quadrilateral if the panel is expected to be rectangular. If the panels are always rectangular but perspective-distorted, a 4-corner polygon is often enough.

### 2. Use RGB as Support, Not as the Main Truth

Your RGB and thermal images are synchronized but not pixel-identical. That is still useful.

Use RGB for:

- detecting visible causes such as bird droppings, dirt, vegetation, broken glass, and stains;
- helping annotate panel polygons;
- validating whether a thermal hotspot is caused by visible soiling or by hidden electrical/cell damage.

But for the final thermal anomaly location, use the **thermal panel polygon** as the main coordinate system.

Because the cameras have different viewpoints, do not simply resize or overlay RGB on thermal. Use one of these fusion levels:

| Fusion level | Difficulty | Recommendation |
|---|---:|---|
| No fusion: process thermal and RGB separately, compare at panel level | Easy | Good first version |
| Approximate homography per panel | Medium | Good if panel corners are found in both images |
| Full RGB-thermal camera calibration | Harder | Best long-term if the camera rig is fixed |

For a first strong version:

1. Detect panel polygons in thermal.
2. Detect panel polygons in RGB.
3. Match panels by timestamp and approximate spatial order.
4. For each matched panel, compute a panel-local homography.
5. Compare anomalies in normalized panel coordinates, not raw image coordinates.

That avoids the problem that the RGB image is larger and slightly shifted.

### 3. Rectify Each Panel Before Anomaly Detection

After detecting the panel polygon, transform it into a normalized rectangle:

```text
angled trapezoid panel in image
        ↓
perspective transform / homography
        ↓
flat panel coordinate image
        ↓
thermal anomaly detection only inside this panel
```

This is extremely important. Once rectified, the problem becomes much easier:

- cells become approximately rectangular;
- hot cells can be compared to neighboring cells;
- line anomalies become horizontal or vertical patterns;
- edge anomalies can be separated from inner-surface anomalies;
- cold gaps, sky, frame, grass, and metal are excluded.

### 4. Detect Anomalies Inside the Normalized Panel

Use different detectors for different anomaly groups. Do not force one model to do everything.

| Anomaly group | Visual/thermal pattern | Best detector |
|---|---|---|
| **Single hot cell** | One cell or part of a cell is warmer, often blurred | Local temperature residual + cell-grid comparison |
| **Multiple hot cells** | Several neighboring cells are warmer | Connected components on residual heat map |
| **Bypassed substring / diode issue** | About 1/3 or 2/3 of the module is warmer, sometimes with a string-like pattern | Geometry-aware stripe/region analysis |
| **Hot dot / bird dropping hotspot** | Small hot dot; RGB may show droppings | Thermal blob + RGB soiling detector |
| **Dropping streak / dirt streak** | Dot plus thin line/streak | RGB segmentation + thermal confirmation |
| **Cold shadow / cold spot** | Cold object-shaped area | Cold residual detection, usually lower priority |
| **Edge/frame anomaly** | Anomaly touches border/frame | Separate edge-zone analysis |
| **Whole panel/string hotter** | Full module or string is warmer than neighbors | Panel-to-panel temperature comparison |

For the subtle blurred 10–20 cm hot-cell anomalies you described, I would not start with YOLO object detection. YOLO may miss them because the boundary is soft. A better approach is:

1. crop and rectify the panel;
2. normalize temperature inside the panel;
3. estimate the local background temperature;
4. compute a residual heat map;
5. threshold by adaptive/local statistics;
6. group blobs;
7. classify blob shape as cell-like, dot-like, line-like, edge-like, etc.

## Keep Two Image Versions

For thermal images, keep two versions:

| Version | Purpose |
|---|---|
| **Raw/radiometric or original grayscale** | Measurement, temperature comparison, real anomaly scoring |
| **Enhanced image: CLAHE, denoise, contrast stretch** | Model input, visualization, easier segmentation |

Do **not** measure anomaly severity from the enhanced image. Enhancement can exaggerate or hide small temperature differences. Use enhanced images only to help segmentation or visualization.

## What I Would Build First

### Version 1: Strong Practical Baseline

1. Manually label **80–120 thermal images** with `panel_inner_active_area` polygons.
2. Use **SAM2**, Label Studio, or CVAT to accelerate polygon labeling.
3. Train **YOLO segmentation** on these polygons.
4. Output each panel mask.
5. Convert each mask to a polygon or quadrilateral.
6. Perspective-rectify every panel.
7. Run simple thermal residual anomaly detection inside each panel.
8. Save output as:
   - original image with panel polygons;
   - rectified panel crops;
   - anomaly masks;
   - JSON with polygon coordinates and anomaly coordinates.

### Version 2: Better Geometry

Train two models:

| Model | Output |
|---|---|
| `panel_detector_obb.pt` | Four corners / rotated panel box |
| `panel_detector_seg.pt` | Exact active-area mask |

Use OBB for fast, reliable panel location, then segmentation for the precise inner active area. This is often more robust than segmentation alone.

### Version 3: RGB + Thermal Fusion

Add RGB processing:

- RGB panel polygon detector;
- RGB bird-dropping / dirt / vegetation detector;
- per-panel RGB-to-thermal mapping;
- final anomaly label with cause confidence.

Example output:

```json
{
  "anomaly_type": "hot_cell_with_visible_dropping",
  "thermal_confidence": 0.87,
  "rgb_cause": "bird_dropping",
  "rgb_cause_confidence": 0.74,
  "panel_polygon_thermal": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
}
```

## Recommendation

Use this order:

1. **Panel polygon extraction**
2. **Panel rectification**
3. **Subtle thermal anomaly detection inside the panel**
4. **RGB cause classification**
5. **Edge/frame/metal/support/background anomaly handling**

Your approach is right, but I would make it stricter:

> Do not detect “anomalies in the image.” Detect **panels first**, normalize each panel, then detect **thermal deviations inside the active photovoltaic surface only**.

For the best result, the most reliable model stack is:

```text
YOLO-OBB or YOLO-seg fine-tuned on your thermal/RGB data
        ↓
polygon cleanup / quadrilateral fitting
        ↓
panel perspective rectification
        ↓
thermal residual anomaly detection
        ↓
RGB cause detector for bird droppings / dirt / vegetation
        ↓
final anomaly classification and JSON export
```

The public models and datasets are useful for ideas and bootstrapping, but your camera angle, ground-rover viewpoint, thermal contrast, panel layout, and RGB/thermal offset are specific enough that **a small custom fine-tune will likely beat any already trained generic model**.
