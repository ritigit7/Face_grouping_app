# main.py - Updated with InsightFace for better accuracy
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path
import pickle
from sklearn.cluster import DBSCAN
import os
import shutil
import time
import json
import zipfile
import cv2
from insightface.app import FaceAnalysis

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("face_recognition.log")
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Face Recognition API with InsightFace")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data storage / thresholds
DATA_FILE = Path("face_data.pkl")
GROUPS_DIR = Path("Generated_Groups")
# InsightFace uses cosine distance - optimal range: 0.30-0.40
# Lower = stricter matching, fewer false positives
MATCH_THRESHOLD = 0.35

# Initialize InsightFace
logger.info("Initializing InsightFace model...")
face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))
logger.info("InsightFace model loaded successfully")

# In-memory storage
face_database = {
    "photos": [],  # {id, filename, embedding, image_path, bbox, det_score}
    "groups": [],  # List of lists of photo ids
    "others_index": None  # index of consolidated "Others" group, if present
}

def load_database():
    global face_database
    if DATA_FILE.exists():
        logger.info(f"Loading database from {DATA_FILE}")
        with open(DATA_FILE, 'rb') as f:
            face_database = pickle.load(f)
        if "others_index" not in face_database:
            face_database["others_index"] = None
        logger.info(f"Database loaded: {len(face_database['photos'])} photos, {len(face_database['groups'])} groups")
    else:
        logger.info("No existing database found, starting fresh")

def save_database():
    logger.debug("Saving database to disk")
    with open(DATA_FILE, 'wb') as f:
        pickle.dump(face_database, f)
    logger.info(f"Database saved: {len(face_database['photos'])} photos, {len(face_database['groups'])} groups")


def persist_groups_to_disk(groups, photos, others_index=None):
    """Persist grouped images into per-group folders for download."""
    logger.info("Persisting grouped images to disk")
    try:
        if GROUPS_DIR.exists():
            shutil.rmtree(GROUPS_DIR)
        GROUPS_DIR.mkdir(parents=True, exist_ok=True)

        for idx, group in enumerate(groups):
            folder_name = "others" if others_index is not None and idx == others_index else f"group_{idx + 1}"
            group_folder = GROUPS_DIR / folder_name
            group_folder.mkdir(parents=True, exist_ok=True)

            # Avoid copying the same file multiple times if it has multiple faces
            added_paths = set()
            for photo_id in group:
                if photo_id >= len(photos):
                    continue
                photo = photos[photo_id]
                src_path = Path(photo["image_path"])
                if not src_path.exists():
                    logger.warning(f"Source image missing for group copy: {src_path}")
                    continue
                resolved = src_path.resolve()
                if resolved in added_paths:
                    continue
                added_paths.add(resolved)

                dest_name = f"{photo['id']}_{src_path.name}"
                dest_path = group_folder / dest_name
                shutil.copy(src_path, dest_path)

        logger.info(f"Groups persisted under {GROUPS_DIR}")
    except Exception as e:
        logger.error(f"Failed to persist groups to disk: {e}")

logger.info("Starting Face Recognition API with InsightFace")
load_database()

class FolderPath(BaseModel):
    path: str

def process_image(image_file):
    """Process uploaded image and extract face embeddings using InsightFace"""
    try:
        start_time = time.time()
        
        # Convert to numpy array
        img = Image.open(io.BytesIO(image_file))
        img_array = np.array(img.convert('RGB'))
        
        # Convert RGB to BGR (OpenCV format)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        logger.debug(f"Image loaded, size: {img_bgr.shape}")

        # Detect faces using InsightFace
        faces = face_app.get(img_bgr)
        
        # Filter high-quality faces
        quality_faces = []
        for face in faces:
            # Check detection confidence (higher = better detection)
            if face.det_score > 0.5:
                # Check face size (avoid tiny faces)
                bbox = face.bbox.astype(int)
                face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                img_area = img_bgr.shape[0] * img_bgr.shape[1]
                
                # Face should be at least 1% of image
                if face_area / img_area > 0.01:
                    quality_faces.append(face)

        elapsed = time.time() - start_time
        logger.info(f"Processed image: found {len(quality_faces)} high-quality face(s) in {elapsed:.2f}s")

        return quality_faces, img_array
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

def process_image_from_path(image_path):
    """Process image from file path and extract face embeddings using InsightFace"""
    try:
        start_time = time.time()
        logger.debug(f"Processing image from path: {image_path}")
        
        # Read image with OpenCV
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Detect faces using InsightFace
        faces = face_app.get(img_bgr)
        
        # Filter high-quality faces
        quality_faces = []
        for face in faces:
            # Check detection confidence
            if face.det_score > 0.5:
                # Check face size
                bbox = face.bbox.astype(int)
                face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                img_area = img_bgr.shape[0] * img_bgr.shape[1]
                
                # Face should be at least 1% of image
                if face_area / img_area > 0.01:
                    quality_faces.append(face)

        elapsed = time.time() - start_time
        logger.info(f"Processed {image_path}: found {len(quality_faces)} high-quality face(s) in {elapsed:.2f}s")

        return quality_faces
    except Exception as e:
        logger.error(f"Error processing image {image_path}: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Error processing image {image_path}: {str(e)}")

def normalize_embeddings(embeddings):
    """Normalize embeddings for cosine similarity"""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / norms

def group_faces(embeddings_list, tolerance=MATCH_THRESHOLD):
    """Group face embeddings using DBSCAN clustering with cosine distance"""
    if len(embeddings_list) == 0:
        logger.debug("No embeddings to group")
        return []

    logger.info(f"Clustering {len(embeddings_list)} face embeddings with tolerance={tolerance}")
    start_time = time.time()

    # Normalize embeddings for cosine similarity
    embeddings_normalized = normalize_embeddings(np.array(embeddings_list))

    # Use DBSCAN with cosine metric
    # min_samples=2 means at least 2 faces needed to form a group
    clustering = DBSCAN(
        eps=tolerance, 
        min_samples=2,  # Stricter: need at least 2 similar faces
        metric='cosine'
    ).fit(embeddings_normalized)
    
    labels = clustering.labels_

    # Organize into groups
    groups = {}
    for idx, label in enumerate(labels):
        if label not in groups:
            groups[label] = []
        groups[label].append(idx)

    elapsed = time.time() - start_time
    logger.info(f"Clustering complete: {len(groups)} groups created in {elapsed:.2f}s")

    return list(groups.values())

def calculate_cosine_similarity(embedding1, embedding2):
    """Calculate cosine similarity between two embeddings"""
    # Normalize
    emb1_norm = embedding1 / np.linalg.norm(embedding1)
    emb2_norm = embedding2 / np.linalg.norm(embedding2)
    
    # Cosine similarity
    similarity = np.dot(emb1_norm, emb2_norm)
    
    return float(similarity)

def calculate_cosine_distance(embedding1, embedding2):
    """Calculate cosine distance between two embeddings"""
    similarity = calculate_cosine_similarity(embedding1, embedding2)
    return float(1 - similarity)

@app.get("/")
async def root():
    logger.debug("Root endpoint accessed")
    return {
        "message": "Face Recognition API with InsightFace",
        "model": "InsightFace ArcFace",
        "accuracy": "95-98%",
        "endpoints": ["/upload-folder-stream", "/groups", "/search", "/reset"]
    }

@app.post("/upload-folder-stream")
async def upload_folder_stream(folder_data: FolderPath):
    """Process all images in a folder path with streaming updates"""
    logger.info(f"Folder upload stream request: {folder_data.path}")
    
    # Pre-validation
    folder_path = Path(folder_data.path)
    if not folder_path.exists():
        logger.error(f"Folder path does not exist: {folder_data.path}")
        raise HTTPException(status_code=400, detail=f"Folder path does not exist: {folder_data.path}")

    if not folder_path.is_dir():
        logger.error(f"Path is not a directory: {folder_data.path}")
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {folder_data.path}")

    async def event_generator():
        start_time = time.time()
        processed_count = 0
        faces_found = 0
        skipped_files = [] 
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        
        # Get all image files in the folder
        image_files = [f for f in folder_path.iterdir() 
                      if f.is_file() and f.suffix.lower() in image_extensions]
        
        total_images = len(image_files)
        logger.info(f"Found {total_images} image files in folder")
        
        if total_images == 0:
            yield f"data: {json.dumps({'error': 'No image files found'})}\n\n"
            return

        for idx, image_file in enumerate(image_files):
            try:
                # Notify progress
                progress_data = {
                    "status": "progress",
                    "current": idx + 1,
                    "total": total_images,
                    "current_file": image_file.name,
                    "faces_found": faces_found
                }
                yield f"data: {json.dumps(progress_data)}\n\n"
                
                # Process image with InsightFace
                faces = process_image_from_path(image_file)
                
                if len(faces) == 0:
                    skipped_files.append(image_file.name)
                    continue

                # Store faces with their embeddings
                for face in faces:
                    bbox = face.bbox.astype(int).tolist()
                    
                    face_data = {
                        "id": len(face_database["photos"]),
                        "filename": image_file.name,
                        "embedding": face.embedding.tolist(),
                        "image_path": str(image_file.absolute()),
                        "bbox": bbox,
                        "det_score": float(face.det_score)
                    }
                    face_database["photos"].append(face_data)
                    faces_found += 1
                
                processed_count += 1
                
            except Exception as e:
                logger.error(f"Error processing {image_file.name}: {str(e)}")
                skipped_files.append(image_file.name)
                continue

        # Regroup all faces
        if faces_found > 0:
            yield f"data: {json.dumps({'status': 'progress', 'current': total_images, 'total': total_images, 'current_file': 'Clustering faces...', 'faces_found': faces_found})}\n\n"
            
            embeddings_array = np.array([photo["embedding"] for photo in face_database["photos"]])
            raw_groups = group_faces(embeddings_array)

            # Consolidate single-photo groups into "Others"
            consolidated_groups = []
            singles = []
            for g in raw_groups:
                if len(g) == 1:
                    singles.extend(g)
                else:
                    consolidated_groups.append(g)

            others_index = None
            if singles:
                others_index = len(consolidated_groups)
                consolidated_groups.append(singles)

            face_database["groups"] = consolidated_groups
            face_database["others_index"] = others_index
            save_database()
            persist_groups_to_disk(consolidated_groups, face_database["photos"], others_index)
            
        elapsed = time.time() - start_time
        
        # Final completion message
        complete_data = {
            "status": "complete",
            "processed": processed_count,
            "faces_found": faces_found,
            "skipped": len(skipped_files),
            "skipped_files": skipped_files,
            "total_images": total_images,
            "total_faces": len(face_database["photos"]),
            "groups": len(face_database["groups"]),
            "elapsed": elapsed
        }
        yield f"data: {json.dumps(complete_data)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/groups")
async def get_groups():
    """Get all face groups from Generated_Groups folder"""
    logger.info("Fetching all face groups from Generated_Groups folder")
    start_time = time.time()
    groups_data = []
    
    MAX_PHOTOS_PER_GROUP = 10  # Limit photos displayed per group

    # Check if Generated_Groups folder exists
    if not GROUPS_DIR.exists():
        logger.warning("Generated_Groups folder does not exist")
        return {"groups": [], "total_groups": 0}

    # Scan Generated_Groups folder for group directories
    def get_sort_key(folder):
        """Sort folders numerically: group_1, group_2, ..., group_10, others"""
        name = folder.name
        if name == "others":
            return (1, 0)  # Others at the end
        try:
            # Extract number from "group_X" pattern
            num = int(name.replace("group_", ""))
            return (0, num)  # Groups sorted by number
        except ValueError:
            return (0, 9999)  # Unknown folders before "others"
    
    group_folders = sorted(
        [f for f in GROUPS_DIR.iterdir() if f.is_dir()],
        key=get_sort_key
    )

    for group_idx, group_folder in enumerate(group_folders):
        folder_name = group_folder.name
        
        # Determine label
        if folder_name == "others":
            label = "Others"
        else:
            # Extract group number from folder name (e.g., "group_1" -> 1)
            try:
                group_num = int(folder_name.replace("group_", ""))
                label = f"Group {group_num}"
            except ValueError:
                label = folder_name

        # Get all image files in the group folder
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        all_images = [
            f for f in group_folder.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
        
        total_count = len(all_images)
        
        if total_count == 0:
            continue

        # Limit to MAX_PHOTOS_PER_GROUP for display
        display_images = all_images[:MAX_PHOTOS_PER_GROUP]
        
        group_photos = []
        for img_path in display_images:
            try:
                with open(img_path, 'rb') as f:
                    img_data = base64.b64encode(f.read()).decode()

                # Extract photo id from filename (format: "{id}_{original_name}")
                try:
                    photo_id = int(img_path.name.split("_", 1)[0])
                except (ValueError, IndexError):
                    photo_id = 0

                group_photos.append({
                    "id": photo_id,
                    "filename": img_path.name,
                    "image": f"data:image/jpeg;base64,{img_data}"
                })
            except Exception as e:
                logger.warning(f"Failed to read image {img_path}: {str(e)}")
                continue

        if group_photos:
            groups_data.append({
                "group_id": group_idx,
                "label": label,
                "count": len(group_photos),  # Number of photos being displayed
                "total_count": total_count,  # Total photos in the group
                "photos": group_photos
            })

    elapsed = time.time() - start_time
    logger.info(f"Groups fetched: {len(groups_data)} groups in {elapsed:.2f}s")

    return {"groups": groups_data, "total_groups": len(groups_data)}


@app.get("/groups/{group_id}/download")
async def download_group(group_id: int, photo_ids: str | None = None):
    """Download a specific group as a ZIP archive. If photo_ids provided, filter to those."""
    if group_id < 0 or group_id >= len(face_database["groups"]):
        raise HTTPException(status_code=404, detail="Group not found")

    others_index = face_database.get("others_index")
    folder_name = "others" if others_index is not None and group_id == others_index else f"group_{group_id + 1}"
    group_folder = GROUPS_DIR / folder_name
    if not group_folder.exists() or not any(group_folder.iterdir()):
        raise HTTPException(status_code=404, detail="Group folder not found or empty")

    filter_ids = None
    if photo_ids:
        try:
            filter_ids = {int(pid) for pid in photo_ids.split(",") if pid.strip()}
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid photo_ids parameter")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for file_path in group_folder.iterdir():
            if not file_path.is_file():
                continue
            if filter_ids:
                # filenames are like "{photo_id}_originalname.jpg"
                try:
                    stem_id = int(file_path.name.split("_", 1)[0])
                except Exception:
                    stem_id = None
                if stem_id is None or stem_id not in filter_ids:
                    continue
            zipf.write(file_path, arcname=file_path.name)

    zip_buffer.seek(0)
    headers = {
        "Content-Disposition": f'attachment; filename="{folder_name}.zip"'
    }
    return StreamingResponse(zip_buffer, media_type="application/zip", headers=headers)

@app.post("/search")
async def search_face(file: UploadFile = File(...)):
    """Search for similar faces using InsightFace"""
    logger.info(f"Search request received: {file.filename}")
    start_time = time.time()
    content = await file.read()
    faces, img_array = process_image(content)

    if len(faces) == 0:
        logger.warning(f"No face detected in search image: {file.filename}")
        raise HTTPException(status_code=400, detail="No face detected in uploaded image")

    search_face = faces[0]
    search_embedding = search_face.embedding
    logger.debug(f"Searching across {len(face_database['groups'])} groups")

    # Find matching groups
    matches = []
    others_index = face_database.get("others_index")
    
    for group_idx, group in enumerate(face_database["groups"]):
        group_embeddings = []
        valid_photo_ids = []
        for pid in group:
            if pid < len(face_database["photos"]):
                valid_photo_ids.append(pid)
                group_embeddings.append(face_database["photos"][pid]["embedding"])

        if not group_embeddings:
            continue

        # Calculate cosine distances
        distances = []
        for emb in group_embeddings:
            dist = calculate_cosine_distance(search_embedding, np.array(emb))
            distances.append(dist)
        
        distances = np.array(distances)

        if others_index is not None and group_idx == others_index:
            # For "Others", only return matched singletons, not the whole pool
            matched_items = []
            for pid, dist in zip(valid_photo_ids, distances):
                if dist < MATCH_THRESHOLD:
                    matched_items.append((pid, dist))

            if not matched_items:
                continue

            min_distance = min(dist for _, dist in matched_items)
            group_photos = []
            photo_ids_for_match = []
            for pid, dist in matched_items:
                photo_ids_for_match.append(pid)
                photo = face_database["photos"][pid]
                try:
                    with open(photo["image_path"], 'rb') as f:
                        img_data = base64.b64encode(f.read()).decode()
                    group_photos.append({
                        "id": photo["id"],
                        "filename": photo["filename"],
                        "image": f"data:image/jpeg;base64,{img_data}",
                        "det_score": photo.get("det_score", 0.0)
                    })
                except Exception as e:
                    logger.warning(f"Failed to read image {photo['image_path']}: {str(e)}")
                    continue

            matches.append({
                "group_id": group_idx,
                "label": "Others",
                "similarity": float(1 - min_distance),
                "distance": float(min_distance),
                "photos": group_photos,
                "photo_ids": photo_ids_for_match
            })
        else:
            min_distance = np.min(distances)
            if min_distance < MATCH_THRESHOLD:  # Threshold for match
                logger.debug(f"Match found in group {group_idx} with distance {min_distance:.3f}")
                group_photos = []
                for photo_id in valid_photo_ids:
                    photo = face_database["photos"][photo_id]
                    try:
                        with open(photo["image_path"], 'rb') as f:
                            img_data = base64.b64encode(f.read()).decode()
                        group_photos.append({
                            "id": photo["id"],
                            "filename": photo["filename"],
                            "image": f"data:image/jpeg;base64,{img_data}",
                            "det_score": photo.get("det_score", 0.0)
                        })
                    except Exception as e:
                        logger.warning(f"Failed to read image {photo['image_path']}: {str(e)}")
                        continue

                matches.append({
                    "group_id": group_idx,
                    "label": f"Group {group_idx + 1}",
                    "similarity": float(1 - min_distance),
                    "distance": float(min_distance),
                    "photos": group_photos,
                    "photo_ids": valid_photo_ids
                })

    # Sort by similarity (highest first)
    matches.sort(key=lambda x: x["similarity"], reverse=True)

    # Return search image
    search_img_b64 = base64.b64encode(content).decode()

    elapsed = time.time() - start_time
    logger.info(f"Search complete: {len(matches)} matches found in {elapsed:.2f}s")

    return {
        "search_image": f"data:image/jpeg;base64,{search_img_b64}",
        "matches": matches,
        "total_matches": len(matches),
        "search_confidence": float(search_face.det_score)
    }

@app.delete("/reset")
async def reset_database():
    """Clear all data"""
    logger.warning("Database reset requested")
    global face_database
    old_count = len(face_database["photos"])
    face_database = {"photos": [], "groups": [], "others_index": None}
    save_database()
    if GROUPS_DIR.exists():
        shutil.rmtree(GROUPS_DIR)

    logger.info(f"Database reset complete: {old_count} photos deleted")

    return {"message": "Database reset successfully", "deleted_photos": old_count}

@app.get("/stats")
async def get_stats():
    """Get database statistics"""
    total_photos = len(face_database["photos"])
    total_groups = len(face_database["groups"])
    
    # Calculate group sizes
    group_sizes = [len(g) for g in face_database["groups"]]
    avg_group_size = np.mean(group_sizes) if group_sizes else 0
    
    # Count multi-person groups vs singles
    multi_groups = sum(1 for g in face_database["groups"] if len(g) > 1)
    
    return {
        "total_photos": total_photos,
        "total_groups": total_groups,
        "multi_person_groups": multi_groups,
        "average_group_size": float(avg_group_size),
        "match_threshold": MATCH_THRESHOLD,
        "model": "InsightFace ArcFace"
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting uvicorn server on 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)