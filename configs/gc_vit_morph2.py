import os

project_dir = "outputs/GC_ViT_morph2"
use_timestamp = True # change to False when resuming
use_mlflow= False

description = "MORPH2, gcvit_small, version 2"
_DATA_ROOT = os.environ.get("AGE_DATA_ROOT", "data")

train_dataset = dict(
     type = "pkl_dataset",
     path = _DATA_ROOT,
     dataset = "MORPH2", #MORPH2_rfaligned
     subset = "Train",
     transform = [
          dict(name='Resize', height=224, width=224),
          dict(name='RandomHorizontalFlip', p=0.5),
          dict(name='RandomBrightnessContrast', brightness_limit=0.1, contrast_limit=0.1, p=0.3),
          dict(name='ColorJitter', brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.3),
          dict(name='RandomRotation', limit=5, p=0.2),
          dict(name='GaussianBlur', blur_limit=(3, 5), sigma_limit=(0.1, 1.0), p=0.1),
          dict(name='Normalize', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
          dict(name='RandomSquareErasing', max_holes=2, max_height=32, max_width=32, p=0.3),
     ],
    region_replace={
      "enabled": True,
      "p": 0.25   ,          # apply prob per image
      "use_donor_prob": 0.6 ,# else self-flip
      "num_regions": [1, 2],
      "age_tolerance": 5  ,  # final paper setting: donor within ±5 years
      "feather": 21      ,   # soft edge for the mask
      "color_match": "simple", # per-channel mean/std match
      "mix_labels": True    ,# y' = (1-λ)*y_src + λ*y_donor
    }
)
# tests
# replacement probability 𝑝
# p: 0.10, 0.25, 0.40
# age tolerance  𝜏
# τ: 1, 3, 5
# number of regions  𝐾
# K: 1, {1,2}, 2
# no ARR

valid_dataset = dict(
     type = "pkl_dataset",
     path = _DATA_ROOT,
     dataset = "MORPH2",
     subset = "Val",
     transform = [
          dict(name='Resize', height=224, width=224),
          dict(name='Normalize', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
     ]
)

test_dataset = dict(
     type = "pkl_dataset",
     path = _DATA_ROOT,
     dataset = "MORPH2",
     subset = "Test",
     transform = [
          dict(name='Resize', height=224, width=224),
          dict(name='Normalize', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
     ]
)

model = dict(
     type="gc_vit",          # uses our gc_vit.py wrapper
     variant="gcvit_small",   # TIMM name; change to e.g. "gcvit_small", "gcvit_base"
     pretrained=True,        # load ImageNet-1k weights
     output_layers=[32, 1],   # 2-layer MLP head (32 → 1)
     # center_dim=224,   # default; can omit
     # img_size=224,                  # training-time build size
     # test_img_size=384                    # <-- add this
)

trainer = dict(
     batch_size = 64,
     num_workers=8, 
     pin_memory=True,   
     max_epochs = 80,
     # pretrained_from="/path/to/checkpoints/best.pth",
     # valid_batch_size=16,  # 384 uses more VRAM; adjust as needed
     # test_batch_size=16,  # 384 uses more VRAM; adjust as needed
     max_grad_norm=1.0,                
     gradient_accumulation_steps = 1,
     early_stopping_patience = 200,
     
     # sampler=dict(
     #      name='weighted_random',
     #      by='gender_ethnicity',   # strongest version
     #      power=1.0,
     #      replacement=True,
     # ),
     optimizer = dict(
          type = "AdamW",
          lr = 2e-4,
          weight_decay = 0.05,
          use_param_groups=True    # defaults True
     ),
     scheduler = dict(
          type = "WarmupCosineAnnealingLR", #'CosineAnnealingLR', 'WarmupCosineAnnealingLR', 'OneCycleLR', 'ReduceLROnPlateau', 'StepLR', 'ExponentialLR', 'CosineAnnealingWarmRestarts'
          T_max = 60000 ,  # based on Morph2 train size  49520 36000 60000
          eta_min = 1e-6,
          warmup_steps= 1000  #0.1*(80*39616/64) 1000
     ),
#      scheduler=dict(
#           type= "ReduceLROnPlateau",
#           mode= "min",
#           factor= 0.5,
#           patience= 3,
#           threshold= 0.0,
#           min_lr= 1.0e-6,
#           # monitor= "val_mae"
#     ),
#      scheduler=dict(
#         type="OneCycleLR",
#         max_lr=2e-4,  # Set the maximum learning rate
#         steps_per_epoch= int(39616/64),  # Set this to your actual steps per epoch
#         epochs=80,  # Total number of epochs
#         anneal_strategy='cos',  # Optional: specify anneal strategy
#         pct_start=0.1,  # Optional: percentage of the cycle to increase the learning rate
#         cycle_momentum=False  # Optional: whether to use momentum cycling
#     ),
     # checkpoints=dict(                 # Optional Top-K (manager is present)
     #    save_top_k=3, monitor="val_loss", mode="min", save_last=True
     # ),
     loss = dict(
          type = "multi_loss",
          losses = [
               dict(name = "mae_loss", weight = 0.6),
               dict(name = "mse_loss", weight = 0.4),
               # dict(name = "smooth_l1_loss", weight = 0.6),
               # dict(name = "center_loss", weight = 0.1)
          ]
     ),
     metrics = dict(
          type = "age_estimation_metrics",
          metrics = [
               "mae",
               "pc", 
               "cs_5", 
               "cs_10"
          ]
     )
)
