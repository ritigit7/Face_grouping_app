# Face Photo Organizer

Automatically group photos by faces using facial recognition.

## Features

- Upload photos via folder path or individual file upload
- Automatic face detection and grouping
- Search for similar faces
- View organized groups

## Installation

```bash
pip install fastapi uvicorn face_recognition pillow scikit-learn numpy
```

## Usage

### 1. Start the Server

```bash
python main.py
```

The server will start at `http://localhost:8000`

### 2. Open the Web Interface

Open `index.html` in your browser or serve it with:

```bash
python -m http.server 8080
```

Then visit `http://localhost:8080`

### 3. Upload Photos

#### Option A: Folder Path (Recommended)
1. Enter the absolute path to your photos folder in the "Folder Path" field
2. Example: `/home/user/Pictures/vacation_photos`
3. Click "Process Folder"
4. All images in the folder will be processed automatically

#### Option B: Individual Upload
1. Click "Upload Photos"
2. Select multiple images from your file browser
3. Images will be uploaded and processed

### 4. View Groups

After processing, faces will be automatically grouped. Each group shows all photos containing the same person.

### 5. Search by Face

1. Click "Search by Face"
2. Upload a photo of a person
3. The system will find all photos containing that person

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- GIF (.gif)
- WebP (.webp)

## API Endpoints

### POST /upload-folder
Process all images from a folder path

**Request Body:**
```json
{
  "path": "/absolute/path/to/folder"
}
```

**Response:**
```json
{
  "processed": 10,
  "faces_found": 15,
  "skipped": 2,
  "skipped_files": ["image1.jpg", "image2.jpg"],
  "total_images": 12,
  "total_faces": 15,
  "groups": 5
}
```

### POST /upload
Upload individual files (multipart/form-data)

### GET /groups
Get all face groups with images

### POST /search
Search for similar faces

### GET /stats
Get statistics (total photos, groups, etc.)

### DELETE /reset
Clear all data and reset database

## Testing

Generate test dataset:

```bash
python dataset.py
```

This will create a `sample_photos` folder with test images.

## How It Works

1. **Face Detection**: Uses face_recognition library to detect faces in photos
2. **Face Encoding**: Converts each face to a 128-dimensional vector
3. **Clustering**: Uses DBSCAN algorithm to group similar faces
4. **Storage**: Saves face data and groupings in a pickle file

## Troubleshooting

### "Folder path does not exist"
- Make sure to use the absolute path (starting from root: `/home/...` on Linux/Mac or `C:\...` on Windows)
- Check that the folder exists and contains image files

### "No faces detected"
- Ensure images have clear, visible faces
- Try images with better lighting and resolution
- Face must be facing forward for best detection

### Server not connecting
- Check that FastAPI server is running on port 8000
- Update `API_URL` in index.html if using a different port/host

## Notes

- The system processes each face separately, so a photo with 3 people will create 3 face entries
- Grouping tolerance is set to 0.6 (can be adjusted in main.py)
- All uploaded images are copied to the `uploads/` folder
- Face data is stored in `face_data.pkl`
