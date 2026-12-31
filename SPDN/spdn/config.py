STAGES = (
    "sowing",
    "emergence",
    "trefoil",
    "tillering",
    "jointing",
    "booting",
    "heading",
    "flowering",
    "milky ripe",
    "maturing",
)
WEATHER = ("GDD", "RAD", "PET", "SWC")
INDICES = ("NDVI", "NDWI")
DAYS = 397

COLD_GDD = 0.5
WARM_GDD = 3.0
VERNALIZATION_GDD = 7.0
PERSISTENCE = 5
MIN_DORMANCY = 10
K_PRE = 12
K_POST = 20
GAMMA = 1.4
MIN_SEGMENT_GDD = 20.0

WIDTH = 128
HEADS = 4
LAYERS = 2
FEED_FORWARD = 512
CONV_CHANNELS = 64
HIDDEN = 256
ENCODER_DROPOUT = 0.15
DECODER_DROPOUT = 0.10

BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 1.0
EPOCHS = {"calendar": 80, "teacher": 30, "student": 40, "joint": 25}
LEARNING_RATE = {"calendar": 7e-4, "teacher": 5e-4, "student": 5e-4, "joint": 1.5e-4}
TEACHER_FORCING = (1.0, 0.5)
STUDENT_MIX = (0.15, 0.75)
STUDENT_JITTER = 1.5
SMOOTH_L1_DAYS = 3.0
CALENDAR_SIGMA = 4.0
CALENDAR_WEIGHT = 0.5
INTERVAL_WEIGHT = 0.5
