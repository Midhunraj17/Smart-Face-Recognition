const express = require("express");
const cors = require("cors");
require("dotenv").config();

const connectDB = require("./config/db");
const registrationRoutes = require("./routes/registrationRoutes");

const app = express();


app.use(cors({
    origin: "http://localhost:5173"
}));

app.use(express.json());
app.use("/api/registration", registrationRoutes);
app.get("/", (req, res) => {
    res.json({
        message: "Smart Face Recognition API is running"
    });
});

const PORT = process.env.PORT || 5000;

async function startServer() {
    await connectDB();

    app.listen(PORT, () => {
        console.log(`Server running on port ${PORT}`);
    });
}

startServer();