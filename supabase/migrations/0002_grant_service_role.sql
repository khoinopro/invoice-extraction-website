-- 0002_grant_service_role.sql
-- Required when "Grant API access to new tables automatically" is unchecked on project creation.

grant usage on schema public to service_role;
grant all privileges on all tables in schema public to service_role;
grant all privileges on all sequences in schema public to service_role;
