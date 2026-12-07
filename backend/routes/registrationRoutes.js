const express = require("express");

const {
    registerPerson
} = require("../controllers/registrationController");

const router = express.Router();

router.post("/", registerPerson);

module.exports = router;
