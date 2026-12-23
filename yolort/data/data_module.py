# Copyright (c) 2021, yolort team. All rights reserved.

from pathlib import Path
from typing import Any, Callable, List, Optional

import torch.utils.data
from torch.utils.data.dataset import Dataset

from .coco import COCODetection
from .transforms import collate_fn, default_train_transforms, default_val_transforms
from .voc import VOCDetection


class DetectionDataModule:
    """Build standard PyTorch data loaders for variable-sized images and targets."""

    def __init__(
        self,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        test_dataset: Optional[Dataset] = None,
        batch_size: int = 16,
        num_workers: int = 0,
    ) -> None:
        self._train_dataset = train_dataset
        self._val_dataset = val_dataset
        self._test_dataset = test_dataset

        self.batch_size = batch_size
        self.num_workers = num_workers

    def _loader(self, dataset, train=False) -> torch.utils.data.DataLoader:
        if dataset is None:
            raise ValueError("No dataset was provided for this split")
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train,
            drop_last=train,
            collate_fn=collate_fn,
            num_workers=self.num_workers,
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        return self._loader(self._train_dataset, train=True)

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        return self._loader(self._val_dataset)

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        return self._loader(self._test_dataset)


class COCODetectionDataModule(DetectionDataModule):
    def __init__(
        self,
        data_path: str,
        anno_path: Optional[str] = None,
        num_classes: int = 80,
        data_task: str = "instances",
        train_set: str = "train2017",
        val_set: str = "val2017",
        skip_train_set: bool = False,
        skip_val_set: bool = False,
        train_transform: Optional[Callable] = default_train_transforms,
        val_transform: Optional[Callable] = default_val_transforms,
        batch_size: int = 1,
        num_workers: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        anno_path = Path(anno_path) if anno_path else Path(data_path) / "annotations"
        train_ann_file = anno_path / f"{data_task}_{train_set}.json"
        val_ann_file = anno_path / f"{data_task}_{val_set}.json"

        train_dataset = (
            None if skip_train_set else COCODetection(data_path, train_ann_file, train_transform())
        )
        val_dataset = None if skip_val_set else COCODetection(data_path, val_ann_file, val_transform())

        super().__init__(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            *args,
            **kwargs,
        )

        self.num_classes = num_classes


class VOCDetectionDataModule(DetectionDataModule):
    def __init__(
        self,
        data_path: str,
        years: List[str] = ["2007", "2012"],
        train_transform: Optional[Callable] = default_train_transforms,
        val_transform: Optional[Callable] = default_val_transforms,
        batch_size: int = 1,
        num_workers: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        train_dataset, num_classes = self.build_datasets(
            data_path, image_set="train", years=years, transforms=train_transform
        )
        val_dataset, _ = self.build_datasets(
            data_path, image_set="val", years=years, transforms=val_transform
        )

        super().__init__(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            *args,
            **kwargs,
        )

        self.num_classes = num_classes

    @staticmethod
    def build_datasets(data_path, image_set, years, transforms):
        datasets = []
        for year in years:
            dataset = VOCDetection(
                data_path,
                year=year,
                image_set=image_set,
                transforms=transforms(),
            )
            datasets.append(dataset)

        num_classes = len(datasets[0].prepare.CLASSES)

        if len(datasets) == 1:
            return datasets[0], num_classes
        else:
            return torch.utils.data.ConcatDataset(datasets), num_classes
