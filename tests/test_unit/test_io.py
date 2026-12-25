import json
import math
from contextlib import nullcontext
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import pytest
import sleap_io as sio
import xarray as xr
from pytest_lazy_fixtures import lf

from poseinterface.io import (
    _EMPTY_LABELS_ERROR_MSG,
    POSEMARK_FRAME_REGEXP,
    REENCODING_PARAMS,
    _build_output_json_path,
    _check_ffmpeg,
    _convert_movement_ds_to_videolabels,
    _extract_frame_number,
    _generate_posemark_filenames,
    _get_codec_pixelformat,
    _needs_reencoding,
    _pad_integers_to_same_width,
    _parse_lp_image_path,
    _reencode_video,
    _update_image_ids,
    annotations_to_posemark,
    frames_to_posemark,
    predictions_to_posemark,
    split_lp_collected_data,
    video_to_posemark,
)


@pytest.fixture
def sample_movement_ds():
    """
    Build a minimal movement dataset.
    (2 frames, 2 keypoints, 1 individual)
    """
    # Initialise position array with NaN
    # shape: (time, space, keypoints, individuals)
    position_array = np.full((2, 2, 2, 1), np.nan)

    # Fill in frame 0: kpt0=(10, 30), kpt1=(20, 40)
    position_array[0, :, :, 0] = [
        [10.0, 20.0],  # x coordinates
        [30.0, 40.0],  # y coordinates
    ]

    # Fill in frame 1: kpt0=NaN, kpt1=(50, 60)
    position_array[1, :, 1, 0] = [50.0, 60.0]  # x,y

    # Build confidence array
    # shape: (time, keypoints, individuals)
    confidence_array = np.array(
        [
            [
                [0.9],  # kpt0
                [0.8],  # kpt1
            ],  # frame 0
            [
                [np.nan],  # kpt0
                [0.7],  # kpt1
            ],  # frame 1
        ],
        dtype=np.float32,
    )

    # Return dataset
    return xr.Dataset(
        {
            "position": (
                ["time", "space", "keypoint", "individual"],
                position_array,
            ),
            "confidence": (
                ["time", "keypoint", "individual"],
                confidence_array,
            ),
        },
        coords={
            "time": [0, 1],
            "space": ["x", "y"],
            "keypoint": ["Nose", "Tail"],
            "individual": ["id_0"],
        },
    )


@patch("poseinterface.io.coco.convert_labels")
@patch("poseinterface.io.sio.load_file")
@pytest.mark.parametrize(
    "format, output_filename, image_filename, expected_image_id",
    [
        (
            "frame",
            "sub-testSub123_ses-testSes123_cam-testCam123_framelabels.json",
            "sub-testSub123_ses-testSes123_cam-testCam123_frame-3.png",
            3,
        ),
        (
            "clip",
            "sub-testSub123_ses-testSes123_cam-testCam123_"
            "start-3_dur-1_cliplabels.json",
            "sub-testSub123_ses-testSes123_cam-testCam123_frame-3",
            0,
        ),
    ],
)
def test_annotations_to_posemark(
    mock_load_file,
    mock_convert_labels,
    format,
    output_filename,
    image_filename,
    expected_image_id,
    tmp_path,
    sub_ses_cam_ids,
):
    """Test that annotations are converted and saved to the expected location
    and with the expected content."""
    mock_labels = mock_load_file.return_value
    mock_labels.labeled_frames = [Mock(frame_idx=3)]
    mock_labels.videos = [Mock(filename="dummy.mp4")]
    mock_convert_labels.return_value = {
        "images": [
            {
                "id": 0,
                "file_name": image_filename,
            }
        ],
        "annotations": [{"id": 1, "image_id": 0}],
    }

    input_csv = tmp_path / "input.csv"
    output_path = tmp_path / output_filename
    result = annotations_to_posemark(
        input_csv,
        tmp_path,
        format=format,
        **sub_ses_cam_ids,
    )

    assert result == output_path
    assert output_path.exists()

    with open(output_path) as f:
        saved_data = json.load(f)

    assert saved_data == {
        "images": [
            {
                "id": expected_image_id,
                "file_name": image_filename,
            }
        ],
        "annotations": [{"id": 1, "image_id": expected_image_id}],
    }


# Decorators are applied bottom-up, so the bottom-most @patch corresponds
# to the first mock argument and the top-most to the second.
# The order here is therefore deliberately:
#   bottom: sio.load_file  -> mock_load_file  (1st arg)
#   top:    is_dlc_file    -> mock_is_dlc_file (2nd arg)
@patch("poseinterface.io.is_dlc_file")
@patch("poseinterface.io.sio.load_file")
@pytest.mark.parametrize(
    "input_file, error_message, is_dlc",
    [
        ("foo.csv", "default", False),
        (lf("dlc_single_index_in_project_root"), "dlc", True),
        (lf("dlc_multi_index_in_project_root"), "dlc", True),
    ],
)
def test_annotations_to_posemark_invalid(
    mock_load_file,
    mock_is_dlc_file,
    input_file,
    error_message,
    is_dlc,
    tmp_path,
    sub_ses_cam_ids,
):
    # Configure sio.load_file to return empty labeled frames
    mock_load_file.return_value.labeled_frames = []  # empty
    mock_load_file.return_value.videos = []  # empty videos
    # Control whether is_dlc_file identifies the input as a DLC file,
    # so we can verify the correct error message is raised in each case
    mock_is_dlc_file.return_value = is_dlc

    # Check error is raised
    with pytest.raises(
        ValueError, match=_EMPTY_LABELS_ERROR_MSG[error_message]
    ):
        annotations_to_posemark(
            input_file,
            tmp_path,
            **sub_ses_cam_ids,
        )

    # Check is_dlc_file was called
    mock_is_dlc_file.assert_called_once_with(input_file)


@patch("poseinterface.io.sio.load_file")
def test_annotations_to_posemark_not_single_video(
    mock_load_file,
    tmp_path,
    sub_ses_cam_ids,
):
    """Test that error is raised when labels object contains >1 videos."""
    # Mock return value of load_file
    mock_labels = mock_load_file.return_value
    mock_frame = type("MockFrame", (), {"frame_idx": 0})()
    mock_labels.labeled_frames = [mock_frame]  # there are labelled frames
    mock_labels.videos = [1, 2]  # from multiple videos

    # Check error is raised
    with pytest.raises(
        ValueError,
        match=(r"The annotations refer to multiple videos.*Please check .*"),
    ):
        annotations_to_posemark(
            tmp_path / "input.csv",
            tmp_path,
            **sub_ses_cam_ids,
        )


@pytest.mark.parametrize(
    "format, image_ids, frame_numbers, expected_context",
    [
        (
            "frame",
            [1000, 1001, 1004],
            [1000, 1001, 1004],
            nullcontext("sub-a_ses-b_cam-c_framelabels.json"),
        ),
        (
            "clip",
            [0, 1, 2],
            [1000, 1001, 1004],
            nullcontext("sub-a_ses-b_cam-c_start-1000_dur-3_cliplabels.json"),
        ),
        (
            "clip",
            [0, 1, 2],
            [500, 1001, 1004],
            nullcontext("sub-a_ses-b_cam-c_start-0500_dur-3_cliplabels.json"),
        ),
        (
            "clip",
            [],
            [],
            pytest.raises(ValueError, match="No images were found"),
        ),
    ],
)
def test_build_output_json_path(
    format, image_ids, frame_numbers, expected_context, tmp_path
):
    """Test output JSON filename conventions for all formats."""
    coco_data = {
        "images": [
            {
                "id": img_id,
                "file_name": f"sub-a_ses-b_cam-c_frame-{frame_num:05d}.png",
            }
            for img_id, frame_num in zip(image_ids, frame_numbers)
        ],
        "annotations": [],
    }
    with expected_context as expected_filename:
        output_path = _build_output_json_path(
            output_dir=tmp_path / "nested" / "out",
            coco_data=coco_data,
            sub_id="a",
            ses_id="b",
            cam_id="c",
            format=format,
        )

        assert output_path == tmp_path / "nested" / "out" / expected_filename
        assert output_path.parent.exists()


def test_update_image_ids_frame_format():
    """Test that frame-format IDs match session-video frame numbers."""
    input_data = {
        "images": [
            {"id": 234, "file_name": "frame-00011.png"},
            {"id": 100, "file_name": "frame-00012.png"},
        ],
        "annotations": [
            {"id": 1, "image_id": 100},
            {"id": 2, "image_id": 234},
        ],
    }

    data = _update_image_ids(input_data, format="frame")

    assert [img["id"] for img in data["images"]] == [11, 12]
    assert [a["image_id"] for a in data["annotations"]] == [12, 11]


def test_update_image_ids_clip_format():
    """Test that clip-format IDs are 0-based, sorted by frame."""
    input_data = {
        "images": [
            {"id": 5, "file_name": "frame-01002"},
            {"id": 3, "file_name": "frame-01000"},
            {"id": 4, "file_name": "frame-01001"},
        ],
        "annotations": [
            {"id": 1, "image_id": 3},
            {"id": 2, "image_id": 5},
            {"id": 3, "image_id": 4},
        ],
    }

    data = _update_image_ids(input_data, format="clip")

    # Images should be sorted by frame number with 0-based IDs
    assert [img["file_name"] for img in data["images"]] == [
        "frame-01000",
        "frame-01001",
        "frame-01002",
    ]
    assert [img["id"] for img in data["images"]] == [0, 1, 2]
    # Annotations should reference the new 0-based IDs
    assert [a["image_id"] for a in data["annotations"]] == [0, 2, 1]


@pytest.mark.parametrize("format", ["frame", "clip"])
def test_update_image_ids_duplicate_filenames(format):
    """Test that duplicate filenames raise ValueError for both formats."""
    data = {
        "images": [
            {"id": 1, "file_name": "frame-0005.png"},
            {"id": 2, "file_name": "frame-0005.png"},
        ],
        "annotations": [],
    }

    with pytest.raises(ValueError, match="Duplicate image filenames"):
        _update_image_ids(data, format=format)


def test_update_image_ids_duplicate_frame_numbers():
    """Test that distinct filenames mapping to the same frame number raise
    ValueError in frame format."""
    data = {
        "images": [
            {"id": 1, "file_name": "frame-0005.png"},
            {"id": 2, "file_name": "frame-5.png"},
        ],
        "annotations": [],
    }

    with pytest.raises(ValueError, match="Extracted image IDs are not unique"):
        _update_image_ids(data, format="frame")


@pytest.mark.parametrize(
    "filename, frame_regexp, expected_image_id",
    [
        ("img0000.png", r"img(\d*)", 0),
        ("img0234.png", r"img(0\d*)", 234),
        (
            "sub-M708149_ses-20200317_view-topdown_frame-00000.png",
            POSEMARK_FRAME_REGEXP,
            0,
        ),
        ("frame-234", POSEMARK_FRAME_REGEXP, 234),
        ("frame-0234", POSEMARK_FRAME_REGEXP, 234),
        ("frame-0234abcd", POSEMARK_FRAME_REGEXP, 234),
    ],
)
def test_extract_frame_number(filename, frame_regexp, expected_image_id):
    """Test that image id is correctly extracted from filename."""
    image_id = _extract_frame_number(filename, frame_regexp)
    assert isinstance(image_id, int)
    assert image_id == expected_image_id


@pytest.mark.parametrize(
    "filename, frame_regexp",
    [
        ("sub-M708149_ses-20200317_view-topdown_frame.png", r"frame-(0\d*)"),
        # no frame number after "frame-"
        ("frame-234", r"frame-(0\d*)"),
        # no leading zero
        ("sub-M708149_ses-20200317_view-topdown_.png", r"frame-(0\d*)"),
        # no "frame-" prefix
        ("frame-0234", r"img(0\d*)"),
        # regexp does not produce a match
    ],
)
def test_extract_frame_number_invalid(filename, frame_regexp):
    """Test that ValueError is raised when frame number cannot be extracted."""
    with pytest.raises(
        ValueError,
        match=(
            r"No frame number could be extracted from filename.*regexp pattern"
        ),
    ):
        _extract_frame_number(filename, frame_regexp)


@pytest.mark.parametrize(
    "input_file, include_file_extension, expected_json",
    [
        (lf("sleap_h5_file"), False, lf("sleap_h5_file_cliplabels_json")),
        (
            lf("dlc_multi_index_in_video_folder"),
            True,
            lf("dlc_multi_index_framelabels_json"),
        ),
    ],
)
def test_generate_posemark_filenames(
    input_file, include_file_extension, expected_json, sub_ses_cam_ids
):
    generated_filenames = _generate_posemark_filenames(
        sio.load_file(input_file),
        **sub_ses_cam_ids,
        include_file_extension=include_file_extension,
    )
    with open(expected_json) as f:
        frames_data = json.load(f)
    expected_frames_filenames = [
        img["file_name"] for img in frames_data["images"]
    ]
    assert generated_filenames == expected_frames_filenames


def test_pad_integers_to_same_width():
    """Test that integers are padded to the same width with leading zeros."""
    input = [0, 1, 10, 100]
    expected = ["000", "001", "010", "100"]
    assert _pad_integers_to_same_width(input) == expected


# ---------- Frames to PoseMark ----------------


@pytest.fixture
def frames_coco_json(tmp_path):
    """Create a minimal COCO JSON with 3 image entries."""
    data = {
        "images": [
            {"id": 100, "file_name": "sub-A_ses-1_cam-top_frame-0100.png"},
            {"id": 200, "file_name": "sub-A_ses-1_cam-top_frame-0200.png"},
            {"id": 350, "file_name": "sub-A_ses-1_cam-top_frame-0350.png"},
        ],
        "annotations": [],
        "categories": [],
    }
    path = tmp_path / "framelabels.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def frames_source_dir(tmp_path):
    """Create a source directory with DLC-style frame images."""
    src = tmp_path / "source_frames"
    src.mkdir()
    for name in ["img0100.png", "img0200.png", "img0350.png"]:
        (src / name).write_bytes(b"fake png")
    return src


@pytest.fixture
def frames_target_dir(tmp_path):
    """Create an empty target directory."""
    tgt = tmp_path / "target_frames"
    tgt.mkdir()
    return tgt


def test_frames_to_posemark_copies_and_renames(
    frames_source_dir, frames_target_dir, frames_coco_json
):
    """Test that frames are copied with standardised names."""
    frames_to_posemark(frames_source_dir, frames_target_dir, frames_coco_json)

    expected_names = {
        "sub-A_ses-1_cam-top_frame-0100.png",
        "sub-A_ses-1_cam-top_frame-0200.png",
        "sub-A_ses-1_cam-top_frame-0350.png",
    }
    actual_names = {f.name for f in frames_target_dir.glob("*.png")}
    assert actual_names == expected_names


def test_frames_to_posemark_skips_existing(
    frames_source_dir, frames_target_dir, frames_coco_json
):
    """Test that existing target files are not overwritten."""
    existing = frames_target_dir / "sub-A_ses-1_cam-top_frame-0100.png"
    existing.write_bytes(b"do not overwrite")

    frames_to_posemark(frames_source_dir, frames_target_dir, frames_coco_json)

    assert existing.read_bytes() == b"do not overwrite"


def test_frames_to_posemark_raises_for_missing_source(
    frames_target_dir, frames_coco_json, tmp_path
):
    """Test FileNotFoundError when source frame is missing."""
    empty_src = tmp_path / "empty_source"
    empty_src.mkdir()

    with pytest.raises(FileNotFoundError, match="No image files found"):
        frames_to_posemark(empty_src, frames_target_dir, frames_coco_json)


def test_frames_to_posemark_warns_for_partial_match(
    frames_source_dir, frames_target_dir, frames_coco_json
):
    """Test that a warning is emitted when some frames are missing."""
    # Remove one source image so it can't be matched
    (frames_source_dir / "img0200.png").unlink()

    with pytest.warns(UserWarning, match="1 frame.*not found.*skipped"):
        frames_to_posemark(
            frames_source_dir, frames_target_dir, frames_coco_json
        )

    # The two matched frames should still be copied
    actual_names = {f.name for f in frames_target_dir.glob("*.png")}
    assert actual_names == {
        "sub-A_ses-1_cam-top_frame-0100.png",
        "sub-A_ses-1_cam-top_frame-0350.png",
    }


# ---------- Video to PoseMark ----------------


@pytest.mark.parametrize(
    "video_needs_reencoding",
    [False, True],
)
@patch("poseinterface.io._reencode_video")
@patch("poseinterface.io.shutil.copy")
@patch("poseinterface.io._needs_reencoding")
@patch("poseinterface.io._check_ffmpeg")
def test_video_to_posemark(
    mock_check_ffmpeg,
    mock_needs_reencoding,
    mock_copy,
    mock_reencode,
    video_needs_reencoding,
    sub_ses_cam_ids,
    tmp_path,
):
    """Test that video is copied or reencoded with correct output path."""
    input_video = tmp_path / "raw_video.mp4"
    input_video.touch()
    output_dir = tmp_path / "output"

    mock_needs_reencoding.return_value = video_needs_reencoding

    output_video_path = video_to_posemark(
        input_video, output_dir, **sub_ses_cam_ids
    )

    expected = output_dir / "sub-testSub123_ses-testSes123_cam-testCam123.mp4"
    assert output_video_path == expected

    mock_check_ffmpeg.assert_called_once()

    if video_needs_reencoding:
        mock_reencode.assert_called_once_with(input_video, expected)
        mock_copy.assert_not_called()
    else:
        mock_copy.assert_called_once_with(input_video, expected)
        mock_reencode.assert_not_called()


@pytest.mark.parametrize(
    "ffmpeg_available, expected_exception",
    [
        (True, nullcontext()),
        (False, pytest.raises(RuntimeError, match="ffmpeg is required")),
    ],
)
@patch("poseinterface.io._is_ffmpeg_available")
def test_check_ffmpeg(
    mock_is_ffmpeg_available,
    ffmpeg_available,
    expected_exception,
):
    """Test ffmpeg check.

    RuntimeError is raised when ffmpeg is not available,
    otherwise ffmpeg is set as the default video plugin.
    """
    mock_is_ffmpeg_available.return_value = ffmpeg_available

    with expected_exception:
        _check_ffmpeg()

    if ffmpeg_available:
        assert sio.get_default_video_plugin().lower() == "ffmpeg"


@pytest.mark.parametrize(
    "extension, codec_pixelformat, expected_needs_reencoding",
    [
        (
            ".avi",
            None,
            True,
        ),  # wrong suffix, skip encoding check
        (
            ".mp4",
            {"codec": "foo", "pixelformat": "yuv420p"},
            True,
        ),  # wrong codec
        (
            ".mp4",
            {"codec": "h264", "pixelformat": "foo"},
            True,
        ),  # wrong pixelformat
        (
            ".mp4",
            {"codec": "h264", "pixelformat": "yuv420p"},
            False,
        ),  # all good
    ],
)
@patch("poseinterface.io._get_codec_pixelformat")
def test_needs_reencoding(
    mock_get_codec_pixelformat,
    extension,
    codec_pixelformat,
    expected_needs_reencoding,
    tmp_path,
):
    """Test function that determines if video needs reencoding."""
    input_video = tmp_path / f"raw_video.{extension}"
    input_video.touch()

    mock_get_codec_pixelformat.return_value = codec_pixelformat

    assert _needs_reencoding(input_video) == expected_needs_reencoding

    if extension != ".mp4":
        mock_get_codec_pixelformat.assert_not_called()
    else:
        mock_get_codec_pixelformat.assert_called_once_with(input_video)


@patch("poseinterface.io._get_video_encoding_info")
def test_get_codec_pixelformat(mock_get_encoding_info, tmp_path):
    """Test that codec and pixel_format are correctly extracted and renamed."""
    mock_get_encoding_info.return_value = MagicMock(
        codec="h264", pixel_format="yuv420p"
    )

    result = _get_codec_pixelformat(tmp_path / "video.mp4")

    assert result == {"codec": "h264", "pixelformat": "yuv420p"}


@patch("poseinterface.io.sio.save_video")
@patch("poseinterface.io.sio.load_video")
def test_reencode_video(mock_load_video, mock_save_video, tmp_path):
    """Test that video is loaded and saved with correct parameters."""
    video_fps = 100

    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "output.mp4"

    mock_video = MagicMock(fps=video_fps)
    mock_load_video.return_value = mock_video

    _reencode_video(input_path, output_path)

    mock_load_video.assert_called_once_with(input_path)
    mock_save_video.assert_called_once_with(
        mock_video,
        filename=output_path,
        fps=video_fps,
        **REENCODING_PARAMS,
    )


# ---------- predictions to PoseMark ----------------


@patch("poseinterface.io._convert_movement_ds_to_videolabels")
@patch("poseinterface.io.sio.load_video")
@patch("poseinterface.io.load_dataset")
def test_predictions_to_posemark(
    mock_load_dataset,
    mock_load_video,
    mock_convert,
    sample_movement_ds,
    sub_ses_cam_ids,
    get_mock_video,
    tmp_path,
):
    """Test output path, filename, and saved JSON content."""
    # Get movement dataset
    ds = sample_movement_ds

    # Mock video input files
    fake_video = tmp_path / "foo.mp4"
    fake_video.touch()
    mock_video = get_mock_video(n_frames=3)

    # Pre-define a return value for `_convert_movement_ds_to_videolabels`
    convert_output = {
        "images": [{"id": 0, "file_name": "foo", "width": 10, "height": 20}],
        "annotations": [{"id": 1, "image_id": 0}],
        "categories": [{"id": 1, "name": "mouse"}],
    }

    # Mock return values for supporting functions
    mock_load_dataset.return_value = ds
    mock_load_video.return_value = mock_video
    mock_convert.return_value = convert_output

    # Get expected image width and height
    # shape = (n_frames, img_height, img_width, 3)
    _, expected_h, expected_w, _ = mock_video.shape

    # Convert predictions
    result = predictions_to_posemark(
        input_path="fake.csv",
        video_path=fake_video,
        output_dir=tmp_path / "nested" / "out",
        # (use a nested dir from tmp_path to force creation)
        **sub_ses_cam_ids,
        species="mouse",
    )

    # Check surrounding code correctly routes image height to
    # img_h and image width to img_w when calling the
    # _convert_movement_ds_to_videolabels function
    mock_convert.assert_called_once_with(
        ds,
        **sub_ses_cam_ids,
        species="mouse",
        img_h=expected_h,
        img_w=expected_w,
    )

    # Check output file exists with expected name
    assert result.exists()
    assert (
        result.name
        == "_".join(
            [f"{ky.strip('_id')}-{val}" for ky, val in sub_ses_cam_ids.items()]
        )
        + "_videolabels.json"
    )

    # Check output json file contains the mock output from
    # the convert function
    with open(result) as f:
        assert json.load(f) == convert_output


@patch("poseinterface.io.load_dataset")
def test_predictions_to_posemark_video_file_missing(
    mock_load_dataset,
    sample_movement_ds,
    sub_ses_cam_ids,
    tmp_path,
):
    """Check FileNotFoundError is raised when the video path does not exist."""
    mock_load_dataset.return_value = sample_movement_ds

    with pytest.raises(
        FileNotFoundError, match="Input video file does not exist"
    ):
        predictions_to_posemark(
            input_path="fake.csv",
            video_path=tmp_path / "does_not_exist.mp4",
            output_dir=tmp_path,
            **sub_ses_cam_ids,
            species="mouse",
        )


@patch("poseinterface.io.sio.load_video")
@patch("poseinterface.io.load_dataset")
def test_predictions_to_posemark_video_shape_none(
    mock_load_dataset,
    mock_load_video,
    sample_movement_ds,
    sub_ses_cam_ids,
    tmp_path,
):
    """Check ValueError is raised when the loaded video has shape=None."""
    mock_load_dataset.return_value = sample_movement_ds

    # File exists on disk, but load_video can't read its shape
    fake_video = tmp_path / "unreadable.mp4"
    fake_video.touch()
    mock_load_video.return_value = MagicMock(shape=None)

    with pytest.raises(ValueError, match="Could not extract video shape"):
        predictions_to_posemark(
            input_path="fake.csv",
            video_path=fake_video,
            output_dir=tmp_path,
            **sub_ses_cam_ids,
            species="mouse",
        )


def test_convert_movement_ds_to_videolabels(
    sample_movement_ds,
    sub_ses_cam_ids,
):
    """Test that movement dataset is converted to videolabels dict."""
    ds = sample_movement_ds
    sub_id = sub_ses_cam_ids["sub_id"]
    ses_id = sub_ses_cam_ids["ses_id"]
    cam_id = sub_ses_cam_ids["cam_id"]
    img_h, img_w = 480, 640

    coco_data = _convert_movement_ds_to_videolabels(
        ds,
        **sub_ses_cam_ids,
        species="mouse",
        img_h=img_h,
        img_w=img_w,
    )

    assert set(coco_data.keys()) == {
        "images",
        "annotations",
        "categories",
        "tracks",
    }

    assert len(coco_data["images"]) == len(ds.time)
    for k in range(len(coco_data["images"])):
        assert coco_data["images"][k]["file_name"] == (
            f"sub-{sub_id}_ses-{ses_id}_cam-{cam_id}_frame-{k:01d}"
        )
        assert coco_data["images"][k]["width"] == img_w
        assert coco_data["images"][k]["height"] == img_h

    # One category, named after the species
    assert len(coco_data["categories"]) == 1
    assert coco_data["categories"][0]["id"] == 1
    assert coco_data["categories"][0]["name"] == "mouse"
    assert (
        coco_data["categories"][0]["keypoints"] == ds.keypoint.values.tolist()
    )

    # One track per individual, named as in the dataset
    assert coco_data["tracks"] == [
        {"id": 1, "name": ds.individual.values[0], "category_id": 1}
    ]
    assert all(a["category_id"] == 1 for a in coco_data["annotations"])
    assert all(a["track_id"] == 1 for a in coco_data["annotations"])

    # 2 frames x 1 individual = 2 annotations
    assert len(coco_data["annotations"]) == len(ds.time) * len(ds.individual)

    # Frame 0: both keypoints visible, kpt0=(10, 30), kpt1=(20, 40)
    annot0 = coco_data["annotations"][0]
    assert annot0["num_keypoints"] == 2
    assert annot0["keypoints"] == [
        *ds.position.isel(time=0, keypoint=0, individual=0).values.tolist(),
        2.0,
        *ds.position.isel(time=0, keypoint=1, individual=0).values.tolist(),
        2.0,
    ]
    # bbox: [xmin, ymin, width, height]
    assert annot0["bbox"] == [10.0, 30.0, 10.0, 10.0]
    assert annot0["area"] == 100.0

    # Frame 1: kpt0 is NaN, kpt1=(50, 60)
    annot1 = coco_data["annotations"][1]
    assert annot1["num_keypoints"] == 1
    assert annot1["keypoints"] == [
        0.0,
        0.0,
        0.0,
        *ds.position.isel(time=1, keypoint=1, individual=0).values.tolist(),
        2.0,
    ]
    # bbox covers only the single visible keypoint
    assert annot1["bbox"] == [50.0, 60.0, 0.0, 0.0]
    assert annot1["area"] == 0.0


def test_convert_movement_ds_to_videolabels_multiple_individuals(
    sample_movement_ds,
    sub_ses_cam_ids,
):
    """Test that several individuals share one category, told apart by
    ``track_id``.

    https://github.com/neuroinformatics-unit/poseinterface/issues/97
    """
    # A second individual, with the keypoints of the first shifted by 100
    ds = xr.concat(
        [sample_movement_ds, sample_movement_ds + 100],
        dim="individual",
    ).assign_coords(individual=["mouse0", "mouse1"])

    coco_data = _convert_movement_ds_to_videolabels(
        ds,
        **sub_ses_cam_ids,
        species="mouse",
        img_h=480,
        img_w=640,
    )

    assert [c["name"] for c in coco_data["categories"]] == ["mouse"]
    assert coco_data["tracks"] == [
        {"id": 1, "name": "mouse0", "category_id": 1},
        {"id": 2, "name": "mouse1", "category_id": 1},
    ]

    # 2 frames x 2 individuals, all in the one category
    annotations = coco_data["annotations"]
    assert len(annotations) == 4
    assert [a["image_id"] for a in annotations] == [0, 0, 1, 1]
    assert [a["track_id"] for a in annotations] == [1, 2, 1, 2]
    assert all(a["category_id"] == 1 for a in annotations)

    # Each track keeps its own individual's keypoints
    assert annotations[0]["bbox"] == [10.0, 30.0, 10.0, 10.0]
    assert annotations[1]["bbox"] == [110.0, 130.0, 10.0, 10.0]


# ---------- _parse_lp_image_path ----------


@pytest.mark.parametrize(
    "path_str, expected",
    [
        (
            "labeled-data/ses-A/img0001.png",
            ("labeled-data", "ses-A", "img0001.png"),
        ),
        (
            "labeled-data/my-session_cam/img00074921.png",
            ("labeled-data", "my-session_cam", "img00074921.png"),
        ),
        # Windows-style separators
        (
            "labeled-data\\ses-A\\img0001.png",
            ("labeled-data", "ses-A", "img0001.png"),
        ),
    ],
)
def test_parse_lp_image_path(path_str, expected):
    assert _parse_lp_image_path(path_str) == expected


@pytest.mark.parametrize(
    "path_str",
    [
        "img0001.png",  # only one component
        "ses-A/img0001.png",  # missing top-level dir
        "labeled-data/ses-A/subdir/img0001.png",  # four components
    ],
)
def test_parse_lp_image_path_invalid(path_str):
    with pytest.raises(ValueError, match="3 components"):
        _parse_lp_image_path(path_str)


# ---------- split_lp_collected_data ----------


def test_split_creates_one_csv_per_session(lp_collected_data_csv, tmp_path):
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    assert set(results.keys()) == {"ses-A", "ses-B"}
    for path in results.values():
        assert path.exists()


def test_split_output_filenames(lp_collected_data_csv, tmp_path):
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    assert (
        results["ses-A"] == output_dir / "ses-A" / "CollectedData_scorer_a.csv"
    )
    assert (
        results["ses-B"] == output_dir / "ses-B" / "CollectedData_scorer_a.csv"
    )


def test_split_creates_output_dirs(lp_collected_data_csv, tmp_path):
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    for session, path in results.items():
        assert path.parent == output_dir / session
        assert path.parent.is_dir()


def test_split_row_counts(lp_collected_data_csv, tmp_path):
    """Each session CSV should contain only its own rows."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    df_a = pd.read_csv(results["ses-A"], header=[0, 1, 2], index_col=[0, 1, 2])
    df_b = pd.read_csv(results["ses-B"], header=[0, 1, 2], index_col=[0, 1, 2])

    assert len(df_a) == 2
    assert len(df_b) == 2


def test_split_preserves_values(lp_collected_data_csv, tmp_path):
    """Keypoint coordinates must survive the round-trip unchanged."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    df_a = pd.read_csv(results["ses-A"], header=[0, 1, 2], index_col=[0, 1, 2])
    values = df_a.values.tolist()
    assert values[0] == [1.0, 2.0, 3.0, 4.0]
    assert values[1] == [5.0, 6.0, 7.0, 8.0]


def test_split_preserves_nan(lp_collected_data_csv, tmp_path):
    """Missing keypoints (NaN in the source) must remain NaN after
    splitting."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    df_b = pd.read_csv(results["ses-B"], header=[0, 1, 2], index_col=[0, 1, 2])
    # First row of ses-B: paw_l x and y are missing
    row0 = df_b.iloc[0]
    assert math.isnan(row0.iloc[0])  # paw_l x
    assert math.isnan(row0.iloc[1])  # paw_l y
    assert row0.iloc[2] == 9.0  # paw_r x
    assert row0.iloc[3] == 10.0  # paw_r y


def test_split_dlc_compatible_row_index(lp_collected_data_csv, tmp_path):
    """Output CSVs must have a 3-level row MultiIndex matching the DLC
    layout."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    df = pd.read_csv(results["ses-A"], header=[0, 1, 2], index_col=[0, 1, 2])

    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.nlevels == 3
    # Level 0: top-level dir, level 1: session name, level 2: image filename
    top_dirs = df.index.get_level_values(0).unique().tolist()
    sessions = df.index.get_level_values(1).unique().tolist()
    assert top_dirs == ["labeled-data"]
    assert sessions == ["ses-A"]


def test_split_dlc_compatible_column_index(lp_collected_data_csv, tmp_path):
    """Column MultiIndex must have names (scorer, bodyparts, coords) as in
    DLC."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    df = pd.read_csv(results["ses-A"], header=[0, 1, 2], index_col=[0, 1, 2])

    assert isinstance(df.columns, pd.MultiIndex)
    assert list(df.columns.names) == ["scorer", "bodyparts", "coords"]


def test_split_session_order_preserved(lp_collected_data_csv, tmp_path):
    """Sessions appear in the results dict in first-occurrence order."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_csv, output_dir)

    assert list(results.keys()) == ["ses-A", "ses-B"]


def test_split_real_lp_data(lp_collected_data_path, tmp_path):
    """Smoke test against the actual ibl-paw fixture data."""
    output_dir = tmp_path / "out"
    results = split_lp_collected_data(lp_collected_data_path, output_dir)

    expected_sessions = {
        "6c6983ef73834989918332b1a300d17a_left",
        "a92c4b1d46bd457ea1f4414265f0e2d4_left",
    }
    assert set(results.keys()) == expected_sessions
    for path in results.values():
        assert path.exists()
        df = pd.read_csv(path, header=[0, 1, 2], index_col=[0, 1, 2])
        assert len(df) == 3
