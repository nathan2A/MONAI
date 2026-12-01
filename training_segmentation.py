import logging
import os
import sys
from glob import glob

import nibabel as nib
import numpy as np
import torch
import monai



from ignite.engine import (
    Events,
    create_supervised_evaluator,
    create_supervised_trainer,
)
from ignite.handlers import EarlyStopping, ModelCheckpoint

from monai.data import Dataset, DataLoader, decollate_batch

from monai.handlers import (
    MeanDice,
    StatsHandler,
    TensorBoardStatsHandler,
    stopping_fn_from_metric,
)

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityd,
    SpatialPadd,
    RandCropByPosNegLabeld,
    CenterSpatialCropd,
    RandRotate90d,
    EnsureTyped,
    Lambdad,
    Activations,
    AsDiscrete,
    RandScaleIntensityd
)


def main():

    # --------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------

    monai.config.print_config()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Appareil utilisé :", device)

    # --------------------------------------------------
    # 2. Chemins des données
    # --------------------------------------------------

    image_dir = "data_model/training/raw_images"
    seg_dir = "data/training/mask"

    images = sorted(
        glob(os.path.join(image_dir, "*.nii")) +
        glob(os.path.join(image_dir, "*.nii.gz"))
    )

    segs = sorted(
        glob(os.path.join(seg_dir, "*.nii")) +
        glob(os.path.join(seg_dir, "*.nii.gz"))
    )

    if len(images) == 0:
        raise ValueError("Aucune image NIfTI trouvée.")

    if len(segs) == 0:
        raise ValueError("Aucun masque NIfTI trouvé.")

# --------------------------------------------------
# 3. Association images / masques
# --------------------------------------------------

    def get_stem(path):
        name = os.path.basename(path)

        # Suppression de l'extension .nii ou .nii.gz
        if name.endswith(".nii.gz"):
            name = name[:-7]
        elif name.endswith(".nii"):
            name = name[:-4]

        # Suppression du suffixe spécifique au type de fichier
        if name.endswith("-src"):
            name = name[:-4]
        elif name.endswith("-mask"):
            name = name[:-5]

        return name


    # Création du dictionnaire des masques
    seg_by_name = {get_stem(s): s for s in segs}

    files = []

    for img in images:

        name = get_stem(img)

        if name not in seg_by_name:
            raise ValueError(
                f"Masque manquant pour l'image : {os.path.basename(img)}"
            )

        files.append({
            "image": img,
            "label": seg_by_name[name]
        })

    if len(files) < 2:
        raise ValueError(
            "Il faut au moins deux paires image-masque."
        )

    print("Nombre de paires image-masque :", len(files))

    # --------------------------------------------------
    # 4. Vérification des dimensions et des affines
    # --------------------------------------------------

    for item in files:

        image_nii = nib.load(item["image"])
        label_nii = nib.load(item["label"])

        if image_nii.shape != label_nii.shape:
            raise ValueError(
                f"Dimensions différentes pour : {item['image']}"
            )

        if not np.allclose(
            image_nii.affine,
            label_nii.affine,
            atol=1e-4
        ):
            raise ValueError(
                f"Affines différentes pour : {item['image']}"
            )

    print("Vérification des volumes terminée.")

    # --------------------------------------------------
    # 5. Séparation entraînement / validation
    # --------------------------------------------------

    rng = np.random.default_rng(seed=42)

    indices = rng.permutation(len(files))

    n_val = max(1, round(0.2 * len(files)))

    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    train_files = [files[i] for i in train_indices]
    val_files = [files[i] for i in val_indices]

    print("Volumes entraînement :", len(train_files))
    print("Volumes validation :", len(val_files))

    # --------------------------------------------------
    # 6. Transformations
    # --------------------------------------------------

    roi_size = (96, 96, 96)

    # Transformations entraînement

    train_transforms = Compose([

        LoadImaged(keys=["image", "label"]),

        EnsureChannelFirstd(
            keys=["image", "label"]
        ),

        Orientationd(
            keys=["image", "label"],
            axcodes="RAS"
        ),

        ScaleIntensityd(
            keys=["image"]
        ),

        EnsureTyped(
            keys=["image", "label"]
        ),

        # Segmentation binaire : fond = 0, cible = 1
        Lambdad(
            keys="label",
            func=lambda x: (x > 0).float()
        ),

        SpatialPadd(
            keys=["image", "label"],
            spatial_size=roi_size
        ),

        RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=roi_size,
        pos=1,
        neg=1,
        num_samples=4,
        image_key="image",
        image_threshold=0
        ),

        RandRotate90d(
        keys=["image", "label"],
        prob=0.5,
        max_k=3,
        spatial_axes=(0, 1)
    ),

    RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.5
        ),

        EnsureTyped(
            keys=["image", "label"],
            dtype=torch.float32
        )
    ])

    # Transformations validation

    val_transforms = Compose([

        LoadImaged(keys=["image", "label"]),

        EnsureChannelFirstd(
            keys=["image", "label"]
        ),

        Orientationd(
            keys=["image", "label"],
            axcodes="RAS"
        ),

        ScaleIntensityd(
            keys=["image"]
        ),

        EnsureTyped(
            keys=["image", "label"]
        ),

        Lambdad(
            keys="label",
            func=lambda x: (x > 0).float()
        ),

        SpatialPadd(
            keys=["image", "label"],
            spatial_size=roi_size
        ),

        CenterSpatialCropd(
            keys=["image", "label"],
            roi_size=roi_size
        ),

        EnsureTyped(
            keys=["image", "label"],
            dtype=torch.float32
        )
    ])

    # --------------------------------------------------
    # 7. Datasets
    # --------------------------------------------------

    train_ds = Dataset(
        data=train_files,
        transform=train_transforms
    )

    val_ds = Dataset(
        data=val_files,
        transform=val_transforms
    )

    # --------------------------------------------------
    # 8. DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------
    # 9. Création du modèle U-Net 3D
    # --------------------------------------------------

    net = monai.networks.nets.UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)

    loss = loss = monai.losses.DiceCELoss(
    sigmoid=True,
    lambda_dice=1.0,
    lambda_ce=1.0
    )

    lr = 1e-3

    opt = torch.optim.Adam(
        net.parameters(),
        lr=lr
    )

    # --------------------------------------------------
    # 10. Préparation des batches pour Ignite
    # --------------------------------------------------

    def prepare_batch(batch, device, non_blocking):

        image = batch["image"].to(device)
        label = batch["label"].to(device)

        return image, label

    # --------------------------------------------------
    # 11. Entraîneur
    # --------------------------------------------------

    trainer = create_supervised_trainer(
        net,
        opt,
        loss,
        device,
        prepare_batch=prepare_batch
    )

    # --------------------------------------------------
    # 12. Sauvegarde des checkpoints
    # --------------------------------------------------

    os.makedirs("./runs_array/", exist_ok=True)

    checkpoint_handler = ModelCheckpoint(
        "./runs_array/",
        "net",
        n_saved=10,
        require_empty=False
    )

    trainer.add_event_handler(
        Events.EPOCH_COMPLETED,
        checkpoint_handler,
        to_save={
            "net": net,
            "opt": opt
        }
    )

    # --------------------------------------------------
    # 13. Suivi de l'entraînement
    # --------------------------------------------------

    train_stats_handler = StatsHandler(
        name="trainer",
        output_transform=lambda x: x
    )

    train_stats_handler.attach(trainer)

    train_tensorboard_stats_handler = TensorBoardStatsHandler(
        output_transform=lambda x: x
    )

    train_tensorboard_stats_handler.attach(trainer)

    # --------------------------------------------------
    # 14. Configuration de la validation
    # --------------------------------------------------

    validation_every_n_epochs = 1

    metric_name = "Mean_Dice"

    val_metrics = {
        metric_name: MeanDice()
    }

    post_pred = Compose([
        Activations(sigmoid=True),
        AsDiscrete(threshold=0.5)
    ])

    post_label = Compose([
        AsDiscrete(threshold=0.5)
    ])

    # --------------------------------------------------
    # 15. Évaluateur
    # --------------------------------------------------

    evaluator = create_supervised_evaluator(
        net,
        val_metrics,
        device,
        prepare_batch=prepare_batch,

        output_transform=lambda x, y, y_pred: (
            [post_pred(i) for i in decollate_batch(y_pred)],
            [post_label(i) for i in decollate_batch(y)]
        )
    )

    best_model_handler = ModelCheckpoint(
    dirname="./runs_array/",
    filename_prefix="best",
    n_saved=1,
    score_function=lambda engine: engine.state.metrics["Mean_Dice"],
    score_name="val_dice",
    require_empty=False
    )

    evaluator.add_event_handler(
        Events.COMPLETED,
        best_model_handler,
        {"net": net}
    )

    # --------------------------------------------------
    # 16. Exécution de la validation
    # --------------------------------------------------

    @trainer.on(Events.EPOCH_COMPLETED(every=validation_every_n_epochs))
    def run_validation(engine):

        evaluator.run(val_loader)

        print(
            "Epoch :", engine.state.epoch,
            "| Mean Dice :",
            evaluator.state.metrics[metric_name]
        )



    # --------------------------------------------------
    # 17. Early stopping
    # --------------------------------------------------

    early_stopper = EarlyStopping(
        patience=4,
        score_function=stopping_fn_from_metric(metric_name),
        trainer=trainer
    )

    evaluator.add_event_handler(
        Events.COMPLETED,
        early_stopper
    )

    # --------------------------------------------------
    # 18. Suivi de la validation avec TensorBoard
    # --------------------------------------------------

    val_stats_handler = StatsHandler(
        name="evaluator",
        output_transform=lambda x: None,
        global_epoch_transform=lambda x: trainer.state.epoch
    )

    val_stats_handler.attach(evaluator)

    val_tensorboard_stats_handler = TensorBoardStatsHandler(
        output_transform=lambda x: None,
        global_epoch_transform=lambda x: trainer.state.epoch
    )

    val_tensorboard_stats_handler.attach(evaluator)

    # --------------------------------------------------
    # 19. Entraînement
    # --------------------------------------------------

    train_epochs = 50

    state = trainer.run(
        train_loader,
        max_epochs=train_epochs
    )

    print("Entraînement terminé.")
    print(state)


# --------------------------------------------------
# 20. Exécution du programme
# --------------------------------------------------

if __name__ == "__main__":
    main()