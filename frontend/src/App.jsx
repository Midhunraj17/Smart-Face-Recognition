import { useState } from "react";
import CameraCapture from "./components/CameraCapture";
import Identification from "./pages/Identification";
import { registerPerson } from "./services/api";
import "./App.css";

function App() {
const [formData, setFormData] = useState({
personId: "",
name: "",
});

const [captures, setCaptures] = useState([]);
const [loading, setLoading] = useState(false);
const [message, setMessage] = useState("");
const [error, setError] = useState("");
const [currentPage, setCurrentPage] = useState("registration");

function handleChange(event) {
const { name, value } = event.target;


setFormData((previousData) => ({
  ...previousData,
  [name]: value,
}));


}

async function handleSubmit(event) {
event.preventDefault();


setMessage("");
setError("");

if (captures.length < 3 || captures.length > 10) {
  setError("Capture between 3 and 10 face images before registering.");
  return;
}

if (!formData.personId.trim() || !formData.name.trim()) {
  setError("Please enter both the Person ID and full name.");
  return;
}

setLoading(true);

try {
  const result = await registerPerson(formData, captures);

  setMessage(result.message || "Person enrolled successfully!");

  setFormData({
    personId: "",
    name: "",
  });

  setCaptures([]);
} catch (err) {
  setError(err.message || "Something went wrong.");
} finally {
  setLoading(false);
}


}

function handlePageChange(page) {
setCurrentPage(page);
setMessage("");
setError("");
}

return ( <main className="app-container"> <nav className="page-navigation" aria-label="Main navigation">
<button
type="button"
className={currentPage === "registration" ? "active" : ""}
aria-current={currentPage === "registration" ? "page" : undefined}
onClick={() => handlePageChange("registration")}
>
Enrollment </button>


    <button
      type="button"
      className={currentPage === "identification" ? "active" : ""}
      aria-current={currentPage === "identification" ? "page" : undefined}
      onClick={() => handlePageChange("identification")}
    >
      Identification
    </button>
  </nav>

  {currentPage === "registration" ? (
    <section className="registration-card">
      <h1>Smart Face Recognition System</h1>

      <p className="subtitle">
        Register a person using live face capture
      </p>

      <form onSubmit={handleSubmit}>
        <label htmlFor="personId">Person ID</label>

        <input
          id="personId"
          name="personId"
          type="text"
          placeholder="e.g. CIT2026001"
          value={formData.personId}
          onChange={handleChange}
          required
        />

        <label htmlFor="name">Full Name</label>

        <input
          id="name"
          name="name"
          type="text"
          placeholder="Enter full name"
          value={formData.name}
          onChange={handleChange}
          required
        />

        <CameraCapture
          maxCaptures={5}
          onCapturesChange={setCaptures}
        />

        <button type="submit" disabled={loading}>
          {loading ? "Processing Enrollment..." : "Register Person"}
        </button>
      </form>

      {message && (
        <p className="success-message" role="status">
          {message}
        </p>
      )}

      {error && (
        <p className="error-message" role="alert">
          {error}
        </p>
      )}
    </section>
  ) : (
    <Identification />
  )}
</main>


);
}

export default App;
