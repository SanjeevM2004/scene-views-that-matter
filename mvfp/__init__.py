"""Multi-view feature prediction (experiment 1).

A scene encoder sees K posed views (frozen DINOv2 CLS features) and builds a
fixed-size scene latent z. A predictor, given only z and the pose of an unseen
view, predicts that view's frozen DINOv2 feature. z is then evaluated with
frozen attentive probes (object presence on ARKitScenes).
"""

CLASSES = [
    "cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer",
    "toilet", "bathtub", "oven", "dishwasher", "fireplace", "stool", "chair",
    "table", "tv_monitor", "sofa",
]
