# main.py
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import List
from pydantic import BaseModel
import face_recognition
import numpy as np
from PIL import Image
import io
import json
import base64
from pathlib import Path
import pickle
from sklearn.cluster import DBSCAN
import os
import time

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

app = FastAPI(title="Face Recognition API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data storage
UPLOAD_DIR = Path("uploads")
DATA_FILE = Path("face_data.pkl")
UPLOAD_DIR.mkdir(exist_ok=True)

# In-memory storage
face_database = {
    "photos": [],  # {id, filename, encoding, image_path}
    "groups": []   # List of lists of photo ids
}

def load_database():
    global face_database
    if DATA_FILE.exists():
        logger.info(f"Loading database from {DATA_FILE}")
        with open(DATA_FILE, 'rb') as f:
            face_database = pickle.load(f)
        logger.info(f"Database loaded: {len(face_database['photos'])} photos, {len(face_database['groups'])} groups")
    else:
        logger.info("No existing database found, starting fresh")

def save_database():
    logger.debug("Saving database to disk")
    with open(DATA_FILE, 'wb') as f:
        pickle.dump(face_database, f)
    logger.info(f"Database saved: {len(face_database['photos'])} photos, {len(face_database['groups'])} groups")

logger.info("Starting Face Recognition API")
load_database()

class FolderPath(BaseModel):
    path: str

def process_image(image_file):
    """Process uploaded image and extract face encodings"""
    try:
        start_time = time.time()
        img = Image.open(io.BytesIO(image_file))
        img_array = np.array(img.convert('RGB'))
        logger.debug(f"Image loaded, size: {img_array.shape}")

        face_locations = face_recognition.face_locations(img_array, model="hog")
        face_encodings = face_recognition.face_encodings(img_array, face_locations)

        elapsed = time.time() - start_time
        logger.info(f"Processed image: found {len(face_encodings)} face(s) in {elapsed:.2f}s")

        return face_encodings, face_locations, img_array
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

def process_image_from_path(image_path):
    """Process image from file path and extract face encodings"""
    try:
        start_time = time.time()
        logger.debug(f"Processing image from path: {image_path}")
        img = Image.open(image_path)
        img_array = np.array(img.convert('RGB'))

        face_locations = face_recognition.face_locations(img_array, model="hog")
        face_encodings = face_recognition.face_encodings(img_array, face_locations)

        elapsed = time.time() - start_time
        logger.info(f"Processed {image_path}: found {len(face_encodings)} face(s) in {elapsed:.2f}s")

        return face_encodings, face_locations, img_array
    except Exception as e:
        logger.error(f"Error processing image {image_path}: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Error processing image {image_path}: {str(e)}")

def group_faces(encodings_list, tolerance=0.6):
    """Group face encodings using DBSCAN clustering"""
    if len(encodings_list) == 0:
        logger.debug("No encodings to group")
        return []

    logger.info(f"Clustering {len(encodings_list)} face encodings with tolerance={tolerance}")
    start_time = time.time()

    # Use DBSCAN for clustering
    clustering = DBSCAN(eps=tolerance, min_samples=1, metric='euclidean').fit(encodings_list)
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

@app.get("/")
async def root():
    logger.debug("Root endpoint accessed")
    return {"message": "Face Recognition API", "endpoints": ["/upload", "/groups", "/search", "/stats"]}

@app.post("/upload")
async def upload_photos(files: List[UploadFile] = File(...)):
    """Upload multiple photos and process faces"""
    logger.info(f"Upload request received: {len(files)} file(s)")
    start_time = time.time()
    processed_count = 0
    faces_found = 0

    for file in files:
        try:
            logger.debug(f"Processing uploaded file: {file.filename}")
            content = await file.read()
            encodings, locations, img_array = process_image(content)

            if len(encodings) == 0:
                logger.warning(f"No faces found in {file.filename}, skipping")
                continue

            # Save image
            file_path = UPLOAD_DIR / f"{len(face_database['photos'])}_{file.filename}"
            with open(file_path, 'wb') as f:
                f.write(content)
            logger.debug(f"Saved image to {file_path}")

            # Store each face separately
            for encoding, location in zip(encodings, locations):
                face_data = {
                    "id": len(face_database["photos"]),
                    "filename": file.filename,
                    "encoding": encoding.tolist(),
                    "image_path": str(file_path),
                    "location": location
                }
                face_database["photos"].append(face_data)
                faces_found += 1

            processed_count += 1

        except Exception as e:
            logger.error(f"Error processing {file.filename}: {str(e)}")
            continue

    # Regroup all faces
    if faces_found > 0:
        encodings_array = np.array([photo["encoding"] for photo in face_database["photos"]])
        groups = group_faces(encodings_array)
        face_database["groups"] = groups
        save_database()

    elapsed = time.time() - start_time
    logger.info(f"Upload complete: {processed_count} images processed, {faces_found} faces found in {elapsed:.2f}s")

    return {
        "processed": processed_count,
        "faces_found": faces_found,
        "total_faces": len(face_database["photos"]),
        "groups": len(face_database["groups"])
    }

@app.post("/upload-folder")
async def upload_folder(folder_data: FolderPath):
    """Process all images in a folder path"""
    logger.info(f"Folder upload request: {folder_data.path}")
    start_time = time.time()
    folder_path = Path(folder_data.path)

    if not folder_path.exists():
        logger.error(f"Folder path does not exist: {folder_data.path}")
        raise HTTPException(status_code=400, detail=f"Folder path does not exist: {folder_data.path}")

    if not folder_path.is_dir():
        logger.error(f"Path is not a directory: {folder_data.path}")
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {folder_data.path}")

    processed_count = 0
    faces_found = 0
    skipped_files = []

    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}

    # Get all image files in the folder
    image_files = [f for f in folder_path.iterdir()
                   if f.is_file() and f.suffix.lower() in image_extensions]

    logger.info(f"Found {len(image_files)} image files in folder")

    if len(image_files) == 0:
        logger.warning(f"No image files found in folder: {folder_data.path}")
        raise HTTPException(status_code=400, detail=f"No image files found in folder: {folder_data.path}")

    for image_file in image_files:
        try:
            encodings, locations, img_array = process_image_from_path(image_file)

            if len(encodings) == 0:
                logger.warning(f"No faces found in {image_file.name}, skipping")
                skipped_files.append(image_file.name)
                continue

            # Store each face separately (use original path, no copying)
            for encoding, location in zip(encodings, locations):
                face_data = {
                    "id": len(face_database["photos"]),
                    "filename": image_file.name,
                    "encoding": encoding.tolist(),
                    "image_path": str(image_file.absolute()),
                    "location": location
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
        encodings_array = np.array([photo["encoding"] for photo in face_database["photos"]])
        groups = group_faces(encodings_array)
        face_database["groups"] = groups
        save_database()

    elapsed = time.time() - start_time
    logger.info(f"Folder upload complete: {processed_count}/{len(image_files)} images processed, {faces_found} faces found, {len(skipped_files)} skipped in {elapsed:.2f}s")

    return {
        "processed": processed_count,
        "faces_found": faces_found,
        "skipped": len(skipped_files),
        "skipped_files": skipped_files,
        "total_images": len(image_files),
        "total_faces": len(face_database["photos"]),
        "groups": len(face_database["groups"])
    }

@app.get("/groups")
async def get_groups():
    """Get all face groups"""
    logger.info("Fetching all face groups")
    start_time = time.time()
    groups_data = []

    for group_idx, group in enumerate(face_database["groups"]):
        group_photos = []
        for photo_id in group:
            if photo_id < len(face_database["photos"]):
                photo = face_database["photos"][photo_id]

                # Read and encode image
                try:
                    with open(photo["image_path"], 'rb') as f:
                        img_data = base64.b64encode(f.read()).decode()

                    group_photos.append({
                        "id": photo["id"],
                        "filename": photo["filename"],
                        "image": f"data:image/jpeg;base64,{img_data}",
                        "location": photo["location"]
                    })
                except Exception as e:
                    logger.warning(f"Failed to read image {photo['image_path']}: {str(e)}")
                    continue

        if group_photos:
            groups_data.append({
                "group_id": group_idx,
                "count": len(group_photos),
                "photos": group_photos
            })

    # Sort by group size
    groups_data.sort(key=lambda x: x["count"], reverse=True)

    elapsed = time.time() - start_time
    logger.info(f"Groups fetched: {len(groups_data)} groups in {elapsed:.2f}s")

    return {"groups": groups_data, "total_groups": len(groups_data)}

@app.post("/search")
async def search_face(file: UploadFile = File(...)):
    """Search for similar faces"""
    logger.info(f"Search request received: {file.filename}")
    start_time = time.time()
    content = await file.read()
    encodings, locations, img_array = process_image(content)

    if len(encodings) == 0:
        logger.warning(f"No face detected in search image: {file.filename}")
        raise HTTPException(status_code=400, detail="No face detected in uploaded image")

    search_encoding = encodings[0]
    logger.debug(f"Searching across {len(face_database['groups'])} groups")

    # Find matching groups
    matches = []
    for group_idx, group in enumerate(face_database["groups"]):
        group_encodings = [face_database["photos"][pid]["encoding"] for pid in group
                          if pid < len(face_database["photos"])]

        if not group_encodings:
            continue

        # Compare with all faces in group
        distances = face_recognition.face_distance(group_encodings, search_encoding)
        min_distance = np.min(distances)

        if min_distance < 0.6:  # Threshold for match
            logger.debug(f"Match found in group {group_idx} with distance {min_distance:.3f}")
            group_photos = []
            for photo_id in group:
                if photo_id < len(face_database["photos"]):
                    photo = face_database["photos"][photo_id]
                    try:
                        with open(photo["image_path"], 'rb') as f:
                            img_data = base64.b64encode(f.read()).decode()
                        group_photos.append({
                            "id": photo["id"],
                            "filename": photo["filename"],
                            "image": f"data:image/jpeg;base64,{img_data}"
                        })
                    except Exception as e:
                        logger.warning(f"Failed to read image {photo['image_path']}: {str(e)}")
                        continue

            matches.append({
                "group_id": group_idx,
                "similarity": float(1 - min_distance),
                "distance": float(min_distance),
                "photos": group_photos
            })

    # Sort by similarity
    matches.sort(key=lambda x: x["similarity"], reverse=True)

    # Return search image
    search_img_b64 = base64.b64encode(content).decode()

    elapsed = time.time() - start_time
    logger.info(f"Search complete: {len(matches)} matches found in {elapsed:.2f}s")

    return {
        "search_image": f"data:image/jpeg;base64,{search_img_b64}",
        "matches": matches,
        "total_matches": len(matches)
    }

@app.get("/stats")
async def get_stats():
    """Get statistics"""
    logger.debug("Stats endpoint accessed")
    stats = {
        "total_photos": len(face_database["photos"]),
        "total_groups": len(face_database["groups"]),
        "largest_group": max([len(g) for g in face_database["groups"]], default=0)
    }
    logger.info(f"Stats: {stats['total_photos']} photos, {stats['total_groups']} groups")
    return stats

@app.delete("/reset")
async def reset_database():
    """Clear all data"""
    logger.warning("Database reset requested")
    global face_database
    old_count = len(face_database["photos"])
    face_database = {"photos": [], "groups": []}
    save_database()

    # Clear uploads
    files_deleted = 0
    for file in UPLOAD_DIR.glob("*"):
        file.unlink()
        files_deleted += 1

    logger.info(f"Database reset complete: {old_count} photos and {files_deleted} files deleted")

    return {"message": "Database reset successfully"}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting uvicorn server on 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)