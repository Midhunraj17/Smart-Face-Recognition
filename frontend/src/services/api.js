const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export async function registerPerson(personData, captures) {
  if (captures.length < 3 || captures.length > 10) {
    throw new Error("Please capture between 3 and 10 face images.");
  }

  const formData = new FormData();

  formData.append("person_code", personData.personId.trim());
  formData.append("name", personData.name.trim());

  captures.forEach((capture) => {
    formData.append("files", capture.file);
  });

  const response = await fetch(`${API_BASE_URL}/enroll/register`, {
    method: "POST",
    body: formData,
  });

  let data;

  try {
    data = await response.json();
  } catch {
    throw new Error(
      `The server returned an invalid response (HTTP ${response.status}).`
    );
  }

  if (!response.ok) {
    throw new Error(
      data.detail || data.message || "Face enrollment failed."
    );
  }

  return data;
}

export async function recognizePerson(imageFile) {
  const formData = new FormData();

  formData.append("file", imageFile);

  const response = await fetch(`${API_BASE_URL}/recognize`, {
    method: "POST",
    body: formData,
  });

  let data;

  try {
    data = await response.json();
  } catch {
    throw new Error(
      `Invalid server response (HTTP ${response.status}).`
    );
  }

  if (!response.ok) {
    throw new Error(
      data.detail || data.message || "Face recognition failed."
    );
  }

  return data;
}

export async function recognizeMultipleFaces(imageFile) {
  const formData = new FormData();

  formData.append("file", imageFile);

  const response = await fetch(
    `${API_BASE_URL}/recognize/multiple`,
    {
      method: "POST",
      body: formData,
    }
  );

  let data;

  try {
    data = await response.json();
  } catch {
    throw new Error(
      `Invalid server response (HTTP ${response.status}).`
    );
  }

  if (!response.ok) {
    throw new Error(
      data.detail ||
        data.message ||
        "Video frame recognition failed."
    );
  }

  return data;
}