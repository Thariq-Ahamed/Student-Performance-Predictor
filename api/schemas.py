from marshmallow import Schema, fields, validate

class StudentInputSchema(Schema):
    age = fields.Integer(required=True, validate=validate.Range(min=15, max=70))
    attendance_rate = fields.Float(required=True, validate=validate.Range(min=0, max=100))
    gpa = fields.Float(required=True, validate=validate.Range(min=0, max=4.0))
    study_hours_per_week = fields.Float(required=True, validate=validate.Range(min=0, max=168))
    assignments_submitted_pct = fields.Float(required=True, validate=validate.Range(min=0, max=100))
    prior_failures = fields.Integer(required=True, validate=validate.Range(min=0))
    gender = fields.String(required=True)
    family_income_band = fields.String(required=True)
    parental_education = fields.String(required=True)
    employment_status = fields.String(required=True)
    internet_access = fields.String(required=True)

class BatchInputSchema(Schema):
    students = fields.List(fields.Nested(StudentInputSchema), required=True)
