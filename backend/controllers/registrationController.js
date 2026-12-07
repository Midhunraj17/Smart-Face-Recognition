const Person = require("../models/Person");

async function registerPerson(req, res) {
    try {
        const {
            personId,
            name,
            designation,
            department
        } = req.body;

        if (!personId || !name || !designation || !department) {
            return res.status(400).json({
                success: false,
                message: "All person details are required."
            });
        }

        const existingPerson = await Person.findOne({ personId });

        if (existingPerson) {
            return res.status(409).json({
                success: false,
                message: "This person ID is already registered."
            });
        }

        const person = await Person.create({
            personId,
            name,
            designation,
            department,
            faceEmbeddings: [],
            registrationStatus: "PENDING"
        });

        return res.status(201).json({
            success: true,
            message: "Person details saved. Face registration is still pending.",
            person
        });

    } catch (error) {
        if (error.code === 11000) {
            return res.status(409).json({
                success: false,
                message: "This person ID already exists."
            });
        }

        console.error("Registration error:", error);

        return res.status(500).json({
            success: false,
            message: "An error occurred during registration."
        });
    }
}

module.exports = {
    registerPerson
};

