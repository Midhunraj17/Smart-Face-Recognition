
const mongoose = require("mongoose");

const personSchema = new mongoose.Schema(
    {
        personId: {
            type: String,
            required: true,
            unique: true,
            trim: true
        },

        name: {
            type: String,
            required: true,
            trim: true
        },

        designation: {
            type: String,
            required: true,
            trim: true
        },

        department: {
            type: String,
            required: true,
            trim: true
        },

        faceEmbeddings: {
            type: [[Number]],
            default: []
        },

        registrationStatus: {
            type: String,
            enum: ["PENDING", "REGISTERED"],
            default: "PENDING"
        }
    },
    {
        timestamps: true
    }
);

module.exports = mongoose.model("Person", personSchema);
