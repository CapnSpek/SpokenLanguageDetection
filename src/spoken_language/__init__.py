"""Spoken Language Identification package (English, German, Spanish)."""

from spoken_language.audio import (
    apply_normalization,
    compute_nfft,
    envelope,
    extract_clip_mfcc_deltas,
    extract_mfcc_window,
    fit_normalization,
    load_audio,
    pad_or_trim,
    reshape_for_model,
    trim_silence,
)
from spoken_language.config import AUDIO_EXTENSIONS, LANGUAGE_PREFIX_MAP, Config, infer_language
from spoken_language.data import (
    build_features,
    build_tdnn_features,
    has_audio_files,
    is_clean_clip,
    recording_group,
    resolve_dataset_paths,
    resolve_test_dir,
    select_balanced_train_subset,
    select_clean_val_subset,
    split_train_val_dataframe,
)
from spoken_language.inference import predict_audio, predict_paths, resolve_model_files
from spoken_language.models import (
    get_conv_model,
    get_recurrent_model,
    get_tdnn_model,
    register_custom_layers,
)

__all__ = [
    "AUDIO_EXTENSIONS",
    "LANGUAGE_PREFIX_MAP",
    "Config",
    "infer_language",
    "load_audio",
    "envelope",
    "trim_silence",
    "compute_nfft",
    "pad_or_trim",
    "extract_mfcc_window",
    "extract_clip_mfcc_deltas",
    "fit_normalization",
    "apply_normalization",
    "reshape_for_model",
    "register_custom_layers",
    "get_tdnn_model",
    "get_conv_model",
    "get_recurrent_model",
    "has_audio_files",
    "resolve_dataset_paths",
    "resolve_test_dir",
    "recording_group",
    "is_clean_clip",
    "split_train_val_dataframe",
    "select_balanced_train_subset",
    "select_clean_val_subset",
    "build_features",
    "build_tdnn_features",
    "resolve_model_files",
    "predict_audio",
    "predict_paths",
]
