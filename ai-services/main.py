from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from services.face_aligner import align_face
from services.face_detector import decode_image, detect_faces_from_image
from services.face_recognizer import generate_embedding
from services.face_matching import find_best_match
from fastapi.middleware.cors import CORSMiddleware

from services.database import (
    create_person,
    get_person_count,
    initialize_database,
)
from services.face_detector import detect_faces
from services.face_enrollment import process_enrollment_images

app = FastAPI(
    title="Smart Face Recognition AI Service",
    description="AI service for face detection and recognition.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Create the database tables when the application starts.
@app.on_event("startup")
def startup_event():
    initialize_database()


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Smart Face Recognition AI Service is running.",
    }


@app.get("/health")
def health_check():
    return {
        "success": True,
        "status": "healthy",
    }


@app.get("/database/status")
def database_status():
    return {
        "success": True,
        "registered_people": get_person_count(),
    }


@app.post("/enroll/process")
async def process_enrollment_endpoint(
    files: list[UploadFile] = File(
        ...,
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    ),
):
    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one face image.",
        )

    if len(files) < 3:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least three face images "
                   "captured from different angles.",
        )

    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="A maximum of 10 images is allowed per request.",
        )

    image_files = []

    for file in files:
        if (
            not file.content_type
            or not file.content_type.startswith("image/")
        ):
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' is not a valid image file.",
            )

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' is empty.",
            )

        image_files.append(
            (file.filename or "unnamed_image", image_bytes)
        )

    try:
        result = process_enrollment_images(image_files)

        return {
            "success": True,
            "message": "Face enrollment images processed successfully.",
            **result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"Enrollment processing failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="Face enrollment processing failed.",
        ) from error


@app.post("/enroll/register")
async def register_person_endpoint(
    person_code: str = Form(...),
    name: str = Form(...),
    files: list[UploadFile] = File(
        ...,
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    ),
):
    person_code = person_code.strip()
    name = name.strip()

    if not person_code:
        raise HTTPException(
            status_code=400,
            detail="Person ID cannot be empty.",
        )

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Person name cannot be empty.",
        )

    if not 3 <= len(files) <= 10:
        raise HTTPException(
            status_code=400,
            detail="Upload between 3 and 10 face images.",
        )

    image_files = []

    for file in files:
        if (
            not file.content_type
            or not file.content_type.startswith("image/")
        ):
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' is not a valid image file.",
            )

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"'{file.filename}' is empty.",
            )

        image_files.append(
            (file.filename or "unnamed_image", image_bytes)
        )

    try:
        # Detect faces, align them and generate AdaFace embeddings.
        result = process_enrollment_images(image_files)

        # Persist the person and all generated embeddings.
        person_id = create_person(
            person_code=person_code,
            name=name,
            embeddings=result["faces"],
        )

        return {
            "success": True,
            "message": "Person registered successfully.",
            "person": {
                "id": person_id,
                "person_code": person_code,
                "name": name,
                "images_processed": result["images_processed"],
                "embedding_dimensions": result["embedding_dimensions"],
            },
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        # A duplicate person_code is a conflict, not a server failure.
        if "UNIQUE constraint failed: persons.person_code" in str(error):
            raise HTTPException(
                status_code=409,
                detail="This person ID is already registered.",
            ) from error

        print(f"Person registration failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="Person registration failed.",
        ) from error


@app.post("/recognize")
async def recognize_face_endpoint(
    file: UploadFile = File(...),
):
    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:
        image = decode_image(image_bytes)
        faces = detect_faces_from_image(image)

        if not faces:
            raise HTTPException(
                status_code=422,
                detail="No face was detected in the uploaded image.",
            )

        # This initial endpoint handles one face at a time.
        if len(faces) > 1:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Multiple faces detected. Please upload an image "
                    "containing only one person."
                ),
            )

        face = faces[0]
        aligned_face = align_face(image, face["landmarks"])
        embedding = generate_embedding(aligned_face)

        result = find_best_match(embedding)

        return {
            "success": True,
            "face_detection_confidence": face["confidence"],
            **result,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"Face recognition failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="Face recognition failed.",
        ) from error



@app.post("/recognize/multiple")
async def recognize_multiple_faces_endpoint(
    file: UploadFile = File(...),
):
    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    try:
        image = decode_image(image_bytes)
        faces = detect_faces_from_image(image)

        if not faces:
            return {
                "success": True,
                "faces_detected": 0,
                "results": [],
            }

        results = []

        for index, face in enumerate(faces):
            aligned_face = align_face(
                image,
                face["landmarks"],
            )

            embedding = generate_embedding(aligned_face)
            match = find_best_match(embedding)

            results.append({
                "face_index": index,
                "bbox": face["bbox"],
                "face_detection_confidence": face["confidence"],
                **match,
            })

        return {
            "success": True,
            "faces_detected": len(faces),
            "results": results,
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"Multi-face recognition failed: {error}")

        raise HTTPException(
            status_code=500,
            detail="Multi-face recognition failed.",
        ) from error
